// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/sparse.h"
#include <cmath>
#include <cstring>
#include <slang-cpp-prelude.h>
namespace correct {
#include "smoke_correct.cpp"
}
namespace predict {
#include "smoke_predict.cpp"
}
namespace forces {
#include "smoke_forces.cpp"
}
namespace flux {
#include "smoke_flux.cpp"
}

// Half-cell translation across x=-1 to x=0, with analytic first-pass
// estimates. Check correction and independent per-channel extrema revert.
int main() {
  using namespace physika::core;
  using namespace correct;
  Grid grid({"transport",1.f,{},2});
  grid.resize(2);
  auto keys = grid.keys.get<int32_t>("keys",3);
  std::fill_n(keys,6,0);
  keys[0] = -8;
  grid.rebuild();
  uint32_t size[] = {0,grid.lookup.count()-1,1,0,0x3f000000,0,0};
  auto raw = grid.lookup.get<uint32_t>("lookup",2);
  std::vector<Vector<uint32_t,2>> lookup(size[1]+1);
  for (unsigned i=0;i<lookup.size();++i) lookup[i]={raw[2*i],raw[2*i+1]};
  // A zero slot count becomes an all-ones mask on subtraction. Reject
  // it before even the first hash access, including a would-be hit.
  if (tile_row_0({0,0,0}, {keys,6}, {lookup.data(),lookup.size()}, UINT32_MAX) != UINT32_MAX)
    return 33;
  using Q = Vector<float,4>;
  Q old[1024]{}, predicted[1024]{}, result[1024]{};
  float mac[3456]{}, faces[3456]{}, aperture[3456];
  std::fill_n(aperture,3456,1.f);
  for (unsigned row=0;row<2;++row)
    std::fill_n(mac+row*face_slots,512,1.f);
  auto i=cell(-1,3,3), j=512+cell(0,3,3);
  old[i]={1,1,1,7};
  old[j]={0,5,0,0};
  predicted[i]={.5f,.5f,.5f,1};
  predicted[j]={.5f,3.f,.5f,1};
  predicted[j+1].y=2.5f;
  Params_0 p{};
  p.lowX_0=-8;
  p.highX_0=p.highY_0=p.highZ_0=7;
  p.h_0=1;
  p.dt_0=.5f;
  p.items_0=1024;
  GlobalParams_0 globals{{&p,1},{keys,6},{lookup.data(),lookup.size()},{size,7},
                         {{old,1024}},{{mac,3456}},{{aperture,3456}},{{mac,3456}},{{predicted,1024}},
                         {{mac,3456}},{{result,1024}},{{faces,3456}}};
  ComputeVaryingInput range{};
  range.endGroupID={16,1,1};
  float masks[1024]{}, sink[1024]{};
  auto correctSweep=[&] {
    auto sweep=p.sweep_0;
    if (!sweep) {
      globals.faces_0={{faces,3456}};
      smoke_correct(&range,nullptr,&globals);
    }
    globals.faces_0={{masks,1024},{sink,1024}};
    for (auto phase : {2u,1u}) {
      p.sweep_0=phase;
      smoke_correct(&range,nullptr,&globals);
    }
    p.sweep_0=sweep;
  };
  correctSweep();
  if (result[i].x!=.625f || result[i].z!=.625f || result[i].w!=7) return 1;
  // Half-cell trace across the tile seam. The donor interval is [0,1].
  // Predictor .5, reverse sample -.75, corrected 1.375. Keep the
  // squared fraction (1/7)^2 after reflecting the .375 overshoot.
  auto face=face_slots+cell(0,3,3);
  float estimate[3456]{};
  estimate[face]=.5f;
  estimate[face+1]=-2.f;
  mac[cell(-1,3,3)]=0;
  globals.uHat_0={{estimate,3456}};
  correctSweep();
  if (std::abs(faces[face]-(.5f+.125f/7))>1e-6f) return 26;
  globals.uHat_0={{mac,3456}};
  mac[cell(-1,3,3)]=1;
  // An almost empty parcel cannot accept the return heat. Dividing
  // that correction by its volume overflows before the limiter runs.
  old[i].z=100;
  predicted[i].w=2e-38f;
  correctSweep();
  if (result[i].z!=predicted[i].z) return 27;
  predicted[i].w=old[i].z=1;
  // A premixed parcel crosses the seam without dragging its stationary
  // flame integral with it. The same accepted half step moves both masses.
  p.premixed_0=1;
  correctSweep();
  if (result[i].w!=3.5f || result[j].w!=3.5f) return 19;
  p.premixed_0=0;
  // The empty upstream cell rejects a negative correction. The shared
  // seam transfers 1/8 back to the donor without creating mass.
  if (result[j].x!=.375f || result[i-1].x!=0) return 6;
  if (result[i].y!=0 || faces[1728+cell(0,3,3)]!=1) return 2;
  // The same seam now opens into a drain. Nothing returns through
  // the correction and no incoming tracer survives publication.
  p.sinks_0=1;
  // Gas entering a partial sink during this very sweep is exposed
  // for the accepted half second, without altering the upstream flux.
  sink[j]=std::log(.25f);
  p.premixed_0=1;
  correctSweep();
  if (std::abs(result[j].x-.1875f)>1e-6f || std::abs(result[j].w-1.75f)>1e-6f ||
      result[i].x!=.625f) return 25;
  p.premixed_0=0;
  sink[j]=1;
  correctSweep();
  if (result[i].x!=.5f || result[j].x!=0 || result[j].y!=0) return 24;
  p.sinks_0=0;
  old[j].y=9;
  predicted[j].y=5;
  predicted[j+1].y=4.5f;
  correctSweep();
  // A unit correction has only half a unit available. Both cells
  // use the same downward-rounded 7/15 transfer.
  if (std::abs(result[i].y-(.5f-7.f/15))>1e-6f || result[i].x!=.625f) return 3;
  float mass=0, fuel=0;
  for (auto& q : result) {
    if (q.x<0 || q.y<0 || q.z<0) return 7;
    mass+=q.x;
    fuel+=q.y;
  }
  if (mass!=1 || fuel!=10) return 8;
  if (faces[high_face(0,3,3)]!=0) return 5;
  // Subambient contrast travels even without density or fuel.
  old[i]={0,0,-1,0};
  old[j]={};
  predicted[i]=predicted[j]={0,0,-.5f,1};
  predicted[j+1]={};
  correctSweep();
  if (result[i].z!=-.625f || result[j].z!=-.375f) return 9;
  // Later scalar sweeps leave the full-interval face correction intact.
  p.dt_0=1;
  p.sweep_0=2;
  faces[face_slots+cell(0,3,3)]=7;
  correctSweep();
  if (faces[face_slots+cell(0,3,3)]!=7 || result[j].z!=-.375f) return 12;
  p.sweep_0=0;
  // A rejected first donor still has to initialize the carrier if the
  // command window runs out. Never accept its scalar correction.
  p.sweep_0=0;
  size[0]=2;
  size[5]=0;
  result[i].x=9;
  correctSweep();
  if(result[i].x!=9 || faces[face_slots+cell(0,3,3)]!=1) return 12;
  // Odd parity reads the alternate field and writes the canonical one.
  size[0]=0;
  size[5]=1;
  p.sweep_0=1;
  std::fill_n(result,1024,Q{});
  std::fill_n(predicted,1024,Q{});
  result[i]={1,0,0,7};
  predicted[i].x=predicted[j].x=.5f;
  faces[face_slots+cell(0,3,3)]=7;
  correctSweep();
  if(old[i].x!=.625f || old[j].x!=.375f || old[i].w!=7 || faces[face_slots+cell(0,3,3)]!=7) return 13;
  size[5]=0; p.sweep_0=0;
  old[i]={1,1,1,7};
  old[j]={};

  // Damp once before projection. A uniform velocity needs no projection.
  Q zero[1024]{};
  forces::Params_0 f{};
  f.items_0=1024;
  f.dt_0=.5f;
  f.drag_0=2;
  float enthalpy[1024]{};
  forces::GlobalParams_0 force{{&f,1},{keys,6},{lookup.data(),lookup.size()},{size,2},
                               {{zero,1024}},{{zero,1024}},{{mac,3456}},{{faces,3456}},{{result,1024}},{enthalpy,1024},{sink,1024}};
  forces::smoke_forces(&range,nullptr,&force);
  if (std::abs(faces[face_slots+cell(0,3,3)]-std::exp(-1.f))>1e-6f) return 4;

  // One outward face at the seam. A shorter following step must not
  // determine how much fuel leaves this cell or cool the remaining gas.
  std::fill_n(mac,3456,0.f);
  mac[face_slots+cell(0,3,3)]=1;
  predict::Params_0 t{};
  t.items_0=1024;
  t.lowX_0=-8;
  t.highX_0=t.highY_0=t.highZ_0=7;
  t.h_0=1;
  uint32_t tick[3]{};
  auto& status=size[0];
  predict::GlobalParams_0 advect{{&t,1},{keys,6},{lookup.data(),lookup.size()},{size,2},
                                 {{old,1024}},{{mac,3456}},{{aperture,3456}},{{mac,3456}},{{predicted,1024}},
                                 {{faces,3456}},{size,7},{{result,1024}},{tick,3}};
  for (float dt : {.5f,.125f,1.f}) {
    t.dt_0=dt; std::memcpy(size+4,&dt,4);
    predict::smoke_predict(&range,nullptr,&advect);
    if (status || predicted[i].z!=(dt==1 ? 0 : 1) || predicted[i].y!=1-dt ||
        std::abs(predicted[j].z-dt/(1+dt))>1e-6f) return 9;
  }

  // The clip cuts through the second tile. Drain half a cell of both
  // fuel populations then reverse the flow. Only ambient air can return.
  t.highX_0=p.highX_0=0;
  t.premixed_0=p.premixed_0=1;
  auto seamFace=face_slots+cell(0,3,3);
  mac[seamFace]=0;
  mac[seamFace+1]=1;
  old[j]={0,5,0,2};
  size[4]=0x3f000000;
  predict::smoke_predict(&range,nullptr,&advect);
  correctSweep();
  if(result[j].y!=2.5f || result[j].w!=1 || result[j+1].y || result[j+1].w) return 30;
  old[j]=result[j]; old[j+1]=result[j+1];
  mac[seamFace+1]=-1;
  predict::smoke_predict(&range,nullptr,&advect);
  correctSweep();
  if(result[j].y!=2.5f || result[j].w!=1) return 31;
  mac[seamFace+1]=0; mac[seamFace]=1;
  old[j]={};
  t.highX_0=p.highX_0=7;
  t.premixed_0=p.premixed_0=0;

  // Reject scalar overdraw without replaying the momentum trace.
  t.dt_0=2; size[4]=0x40000000;
  predict::smoke_predict(&range,nullptr,&advect);
  if (status!=2) return 13;
  status=0;
  size[4]=0x3f800000;
  t.sweep_0=1;
  faces[face_slots+cell(0,3,3)]=7;
  predict::smoke_predict(&range,nullptr,&advect);
  if (status || predicted[i].y!=0 || faces[face_slots+cell(0,3,3)]!=7) return 14;
  t.sweep_0=0;

  // Divergent flow with two receiving temperatures permits correction
  // on both faces. Weigh the result by the transported carrier volume.
  old[i-1].z=2;
  mac[i]=-.5f;
  size[4]=0x3e800000; t.dt_0=p.dt_0=.25f;
  predict::smoke_predict(&range,nullptr,&advect);
  correctSweep();
  float heat=0;
  for (auto k : {i-1,i,j}) heat+=predicted[k].w*result[k].z;
  if (std::abs(heat-3)>1e-6f || result[i].z==predicted[i].z) return 10;
  // A two-cell face trace can reach the other side of a closed seam.
  // Check that the wall blocks this donor even when both tiles exist.
  std::fill_n(mac,3456,0.f);
  auto target=face_slots+cell(1,3,3);
  mac[target]=2;
  mac[i]=5;
  t.dt_0=1;
  size[4]=0x3e000000;
  predict::smoke_predict(&range,nullptr,&advect);
  if (faces[target]!=5) return 15;
  aperture[face_slots+cell(0,3,3)]=0;
  predict::smoke_predict(&range,nullptr,&advect);
  if (faces[target]!=2) return 16;
  // A Y-face trace stops a quarter cell before the X wall. Its far
  // interpolation corner must not import the Y velocity behind the wall.
  std::fill_n(mac,3456,0.f);
  for (int x : {1,2})
    for (int y : {2,3}) mac[face_slots+cell(x,y,3)]=1.25f;
  mac[512+i]=4;
  mac[512+face_slots+cell(0,3,3)]=2;
  auto tangent=512+target;
  predict::smoke_predict(&range,nullptr,&advect);
  if (faces[tangent]!=2) return 17;
  aperture[face_slots+cell(0,3,3)]=1;
  predict::smoke_predict(&range,nullptr,&advect);
  if (faces[tangent]!=2.5f) return 18;
  // The narrow opening belongs to the right tile. A second application
  // by the left tile would damp its carrier twice. Check exterior slots too.
  float wall[3456]{}, volume[3456]{};
  auto seam=face_slots+negative_face(0,cell(0,3,3));
  auto exterior=face_slots+high_face(0,3,3);
  mac[seam]=110; aperture[seam]=.0625f; wall[seam]=-2;
  mac[exterior]=8; aperture[exterior]=.25f;
  flux::Params_0 params{};
  params.items_0=1024;
  flux::GlobalParams_0 fields{{&params,1},{keys,6},{lookup.data(),lookup.size()},{size,2},
                              {{aperture,3456}},{{wall,3456}},{{mac,3456}},{{volume,3456}}};
  for (int step=0;step<4;++step) flux::smoke_flux(&range,nullptr,&fields);
  if (volume[seam]!=5 || volume[exterior]!=2 || volume[high_face(0,3,3)]!=0) return 10;
  if (mac[seam]!=110 || mac[exterior]!=8) return 11;

  // Equal volumes of 1172 K gas and ambient air carry masses in a
  // 1:4 ratio. Mixing K directly would cross the 650 K ignition point.
  std::fill_n(mac,3456,0.f);
  std::fill_n(result,1024,Q{});
  mac[seam]=1;
  aperture[seam]=1;
  enthalpy[i]=.75f;
  f.burn_0=t.burn_0=5;
  f.drag_0=0;
  sink[i]=1;
  f.sinks_0=1;
  forces::smoke_forces(&range,nullptr,&force);
  if (result[i].z!=0 || faces[seam]!=1) return 25;
  f.sinks_0=0;
  forces::smoke_forces(&range,nullptr,&force);
  std::copy_n(result,1024,old);
  t.dt_0=1;
  std::memcpy(size+4,&t.dt_0,4);
  predict::smoke_predict(&range,nullptr,&advect);
  if (status || std::abs(predicted[j].z-.375f)>1e-6f) return 31;
  t.sweep_0=2;
  for (unsigned parity : {1u,2u}) {
    size[5]=parity;
    std::copy_n(predicted,1024,parity==1 ? result : old);
    predict::smoke_predict(&range,nullptr,&advect);
    if (std::abs(old[j].z-175.8f)>1e-4f) return 32;
  }

  // A long open diagonal characteristic visits 29 cells across both tiles.
  // A consistent directory admits 1 + 22 * 2 steps. A corrupt slot count
  // of two (mask 1) for two rows admits only 23. The march must stop and
  // report its kernel's fault bit instead of looping or changing physics.
  std::fill_n(aperture,3456,1.f);
  using I3 = Vector<int32_t,3>;
  using F3 = Vector<float,3>;
  I3 from{-8,0,0}, end{};
  F3 diagonal{15.5f,7.3f,6.7f};
  Vector<uint32_t,2> slots[2]={{0,~0u},{0,~0u}};
  for (uint32_t row=0;row<2;++row) {
    I3 origin{row ? 0 : -8,0,0};
    uint32_t h=predict::fingerprint_0(origin), k=h&1;
    if (slots[k].y!=~0u) k^=1;
    slots[k]={h,row};
  }
  uint32_t corrupt[7]={2,1,1,0,0x3f000000,0,0};
  tick[0]=0;
  predict::KernelContext_0 clean{&advect};
  if (predict::crossesBarrier_0(from,diagonal,0,&end,&clean) || tick[0]) return 40;
  auto bounded=advect;
  bounded.lookup_0={slots,2};
  bounded.size_0={corrupt,7};
  bounded.status_0={corrupt,7};
  predict::KernelContext_0 tracePredict{&bounded};
  if (!predict::crossesBarrier_0(from,diagonal,0,&end,&tracePredict) || tick[0]!=16) return 41;
  auto checked=globals;
  checked.lookup_0={slots,2};
  checked.size_0={corrupt,7};
  correct::KernelContext_0 traceCorrect{&checked};
  if (!correct::crossesBarrier_0(from,diagonal,0,&end,&traceCorrect) || corrupt[6]!=32) return 42;
  // The next schedule step carries the correction's fault into the tick status.
  t.sweep_0=4;
  t.items_0=1;
  tick[0]=0;
  predict::smoke_predict(&range,nullptr,&bounded);
  if (tick[0]!=32) return 43;

  // Two outgoing Courant fractions of .45 can drain a rising front
  // twice. The donor and both neighbours must agree on each face.
  std::fill_n(old,1024,Q{});
  std::fill_n(predicted,1024,Q{});
  std::fill_n(mac,3456,0.f);
  std::fill_n(aperture,3456,1.f);
  std::fill_n(sink,1024,0.f);
  p={}; p.lowX_0=-8; p.highX_0=p.highY_0=p.highZ_0=7;
  p.items_0=1024; p.premixed_0=p.flameLow_0=p.h_0=1;
  p.sweep_0=1;
  size[0]=size[5]=0; size[2]=1; size[4]=0x3f800000;
  auto center=cell(-4,3,3);
  old[center].w=.5f;
  old[center+1].w=old[center+8].w=1;
  mac[center+1]=mac[512+center+8]=.45f;
  correctSweep();
  float sum=0;
  for(auto value:result) sum+=value.w;
  if(std::abs(sum-2.5f)>1e-6f || result[center+1].w<=1 || result[center+8].w<=1) return 44;
}
