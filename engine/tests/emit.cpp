// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "smoke_emit.cpp"
#include "../solvers/smoke/passes.h"

// A clipped stationary segment in open air. The inlet displaces the
// requested volume and supplies unit-concentration fuel regardless of
// the downstream air/fuel ratio.
int main() {
  using Q = Vector<float,4>;
  Q field[512]{}, result[512]{}, dv[512]{};
  float mac[1728]{}, aperture[1728], before[512]{};
  std::fill_n(aperture,1728,1.f);
  int keys[3]{};
  Vector<uint32_t,2> lookup[2]={{0,0},{0,~0u}};
  uint32_t size[]={1,1}, bins[]={1,0,0,0,6,8,0,1};
  constexpr int i=3+3*8+3*64;
  constexpr float h=.125f;
  float source[14]={3*h,3*h,3*h,.0003f,0,0,0,0,0,1,0,0,0,1};
  Params_0 p{};
  p.items_0=p.sources_0=1;
  p.highX_0=p.highY_0=p.highZ_0=7;
  p.base_0=i;
  p.h_0=h;
  p.end_0=.25f;
  p.dt_0=.01f;
  p.burn_0=5;
  p.outletSigma_0=.65f;
  p.premix_0=.08f;
  float mixed[512]{}, heating[512]{};
  float color[1536]{}, tint[1536]{}, sink[512]{};
  uint32_t faults[1]{};
  GlobalParams_0 globals{{&p,1},{keys,3},{lookup,2},{size,2},{{field,512}},
                         {{mac,1728}},{{aperture,1728}},{source,14},{{result,512}},
                         {{dv,512}},{before,512},{bins,8},{mixed,512},{heating,512},{color,1536},{tint,1536},{sink,512},{faults,1}};
  ComputeVaryingInput range{};
  range.endGroupID={1,1,1};
  auto emit=[&](Q inlet=Q{}) {
    dv[i]=inlet;
    smoke_emit(&range,nullptr,&globals);
  };
  // Through-flow supplies three parts blue to one part red already
  // in the cell. The absolute source may have added no local fill.
  p.colored_0=1;
  field[i].x=1;
  color[3*i]=tint[3*i+2]=1;
  emit({3,0,1.f/293,1});
  if(color[3*i]!=.25f || color[3*i+2]!=.75f) return 30;
  p.sinks_0=1;
  sink[i]=1;
  emit({3,0,1.f/293,1});
  if (result[i].x!=0 || result[i].y!=0 || dv[i].w!=0) return 31;
  p.sinks_0=0;
  p.colored_0=0;
  field[i]={};
  mixed[i]=before[i]=0;
  float fraction=.25f*source[3]/(15.74961f*std::pow(.65f*h,3));
  for (int trial=0;trial<2;++trial) {
    emit();
    if (std::abs(dv[i].w-fraction*((293+result[i].z)/293))>1e-6f) return 1;
    if (std::abs(result[i].y-fraction)>1e-6f) return 2;
    if (std::abs(result[i].z-900*(1-std::exp(-fraction/.01f)))>1e-3f) return 3;
    p.premix_0*=2;
  }
  // Doubling each axis spreads the same flow over eight times the
  // volume without diluting the pilot at the outlet centre.
  p.outletSigma_0=1.3f;
  emit();
  if (std::abs(result[i].y-fraction/8)>1e-6f ||
      std::abs(result[i].z-900*(1-std::exp(-fraction/.01f)))>1e-3f) return 12;
  p.outletSigma_0=.65f;
  // Throttling the open face area does not throttle an imposed mass flow.
  std::fill_n(aperture,1728,.25f);
  p.premixed_0=.6f;
  emit();
  if (std::abs(mixed[i]-.6f*fraction)>1e-6f) return 4;
  if (std::abs(dv[i].w-fraction*(1+.6f/p.premix_0+.4f*result[i].z/293))>1e-6f) return 5;
  if (std::abs(result[i].y-fraction)>1e-6f) return 6;
  std::fill_n(aperture,1728,0.f);
  emit();
  if (result[i].y!=0 || dv[i].w!=0) return 11;
  std::fill_n(aperture,1728,1.f);
  // Both cells are open, but a sealed face separates them.
  source[0]=2*h;
  aperture[i]=0;
  p.obstacles_0=1;
  emit();
  if (result[i].y!=0 || result[i].z!=0 || dv[i].w!=0) return 13;
  // The near side receives the surviving fraction's inverse weight.
  source[0]=3*h;
  source[13]=2;
  emit();
  if (std::abs(result[i].y-2*fraction)>1e-6f) return 14;
  source[13]=1;
  aperture[i]=1;
  p.obstacles_0=0;
  source[0]=3*h;
  source[3]=0;
  p.heatRate_0=120000;
  heating[i]=2;
  emit();
  if (result[i].y!=0 || std::abs(result[i].z-3)>1e-5f ||
      std::abs(std::exp(dv[i].w)-296.f/293)>1e-6f) return 7;
  // A cold fuel-bearing inlet skips react until it crosses ambient.
  field[i]={0,.01f,-93,0};
  p.heatRate_0=0;
  heating[i]=10;
  emit();
  if(result[i].z!=-83 || std::abs(std::exp(dv[i].w)-1.05f)>1e-6f) return 8;
  heating[i]=100;
  emit();
  if(result[i].z!=7 || before[i]!=0 || std::abs(std::exp(dv[i].w)-293.f/200)>1e-6f) return 9;
  // Cooling before the heater must not open extra chemical headroom.
  before[i]=1800-293;
  field[i].z=1400-293;
  heating[i]=550;
  emit();
  if(before[i]!=1800-293 || std::abs(std::exp(dv[i].w)-1800.f/1400)>1e-6f) return 10;
  // A quarter volume of hot gas mixes by carrier mass. Reaction will
  // add log(Tmix/Told) later, so count only the remaining volume here.
  field[i]={};
  before[i]=heating[i]=0;
  mixed[i]=0;
  Q supply{.25f,.02f,.25f/586,.25f};
  emit(supply);
  float ratio=1.25f/1.125f;
  if(result[i].x!=.25f || result[i].y!=.02f || std::abs(mixed[i]-.012f)>1e-6f ||
     std::abs(result[i].z-293*(ratio-1))>5e-5f ||
     std::abs(dv[i].w+std::log(ratio)-.25f)>1e-6f) return 15;
  // Starting at 250 K, an overlapping inlet warms the reservoir to
  // 350 K. A volume of 210 K gas then mixes it back below ambient.
  field[i]={0,.01f,57,0};
  before[i]=-43;
  Q cold{0,.02f,1.f/210,1};
  emit(cold);
  float credit=1+std::log(350.f/250);
  if(result[i].z>=0 || std::abs(dv[i].w-credit)>1e-6f) return 17;
  heating[i]=100;
  emit(cold);
  float finalK=293+result[i].z;
  if(finalK<=293 || std::abs(dv[i].w+std::log(finalK/250)-credit-
                           std::log(finalK/262.5f))>1e-6f) return 18;
  // A point pilot alone can reopen the same warm gate.
  source[3]=.0003f;
  heating[i]=0;
  p.premixed_0=0;
  emit(cold);
  finalK=293+result[i].z;
  if(finalK<=293 || std::abs(dv[i].w-fraction*finalK/293+std::log(finalK/250)-
                             credit-std::log(finalK/262.5f))>1e-6f) return 19;
  // A 300 K mixture already took the warm credit. Dissolving its
  // last 7 K before the pilot must not debit the cold interval again.
  p.fade_0=8;
  emit(Q{0,.02f,1.f/262.5f,1});
  finalK=293+result[i].z;
  if(finalK<=293 || std::abs(dv[i].w-fraction*finalK/293-1-
                             std::log(350.f/300))>1e-6f) return 20;
  p.fade_0=0;
  source[3]=0;
  field[i]={};
  before[i]=heating[i]=0;
  std::fill_n(aperture,1728,0.f);
  emit(supply);
  if(result[i].x!=0 || result[i].y!=0 || result[i].z!=0 || dv[i].w!=0) return 16;
  if(faults[0]) return 40;
  // An obstacle test two cells from the outlet takes two occlusion steps.
  // A consistent one-tile directory (mask 1) admits 23. A corrupt slot
  // count (mask 0) admits one: the march must stop and report its bit.
  std::fill_n(aperture,1728,1.f);
  p.obstacles_0=1;
  p.base_0=5+3*8+3*64;
  emit();
  if(faults[0]) return 41;
  size[1]=0;
  emit();
  if(faults[0]!=64) return 42;
  size[1]=1;
  faults[0]=0;
  // A long dust window takes passes of emitSources sources in reach of the
  // threadgroup. Each carries density, velocity and its place through its
  // output, so the result is that of a pass for every single source, bit for
  // bit. Fillers reach the group's layer of cells but not this cell.
  constexpr uint32_t many=150, pass=physika::smoke::emitSources, fill=(many+1)*pass;
  static_assert(pass==64);
  std::vector<float> burst(14*(many+fill+1));
  for (uint32_t k=0;k<many+fill+1;++k) {
    float* u=&burst[14*k];
    u[0]=(3+.03f*(k%7))*h; u[1]=(3+.05f*(k%5))*h; u[2]=(2.6f+.04f*(k%11))*h;
    u[3]=.0001f*(1+k%3); u[4]=.3f*(k%4); u[5]=-.2f; u[6]=.1f*(k%2);
    u[7]=0; u[8]=.5f; u[9]=0; u[13]=1;
    if (k>=many) { u[0]=10.8f*h; u[1]=u[2]=3*h; }
  }
  // The rows of later passes follow the directory. The tile is row 0.
  auto batched=globals;
  batched.source_0={burst.data(),burst.size()};
  auto walk=[&](std::vector<uint32_t> runs, uint32_t n) {
    std::vector<uint32_t> bins{1,0,0,0,6,uint32_t(6+runs.size())};
    bins.insert(bins.end(),runs.begin(),runs.end());
    p.emitRows_0=uint32_t(bins.size());
    bins.push_back(0);
    batched.bins_0={bins.data(),bins.size()};
    p.emitPass_0=n;
    smoke_emit(&range,nullptr,&batched);
  };
  auto unfinished=[&] { return std::signbit(result[i].x); };
  p.burn_0=p.premixed_0=0;
  p.obstacles_0=1;
  p.base_0=i;
  p.first_source_0=0;
  p.sources_0=many+fill+1;
  for (int k=0;k<512;++k) field[k]=Q{.2f,0,0,0};
  result[i]=dv[i]=Q{};
  walk({many,many+pass+1},0);
  if (!unfinished() || dv[i].x!=pass) return 43;
  for (uint32_t k=0;k<many;++k) {
    auto before=(k+1)*pass;
    walk({many,many+before,k,k+1,many,many+pass-(k+1==many ? 1u : 0u)},k+1);
    if (unfinished()!=(k+1<many)) return 43;
  }
  Q whole=result[i], push=dv[i];
  if (whole.x<=.2f) return 43;
  auto equal=[&](Q a, Q b) { return !std::memcmp(&a,&b,sizeof(Q)); };
  // A gap between two runs doesn't count, and a finished cell stays as it is.
  result[i]=dv[i]=Q{};
  for (uint32_t n=0;n<5;++n) {
    walk({0,90,90,many},n);
    if (unfinished()!=(n<2)) return 44;
  }
  if (!equal(result[i],whole) || !equal(dv[i],push)) return 44;
  // Only sources of the window count.
  p.first_source_0=100;
  p.sources_0=1;
  walk({100,101},0);
  Q single=result[i], kick=dv[i];
  walk({0,many},0);
  if (!equal(result[i],single) || !equal(dv[i],kick)) return 45;
  if (faults[0]) return 46;

  // Tiles that fill up one after another, as pieces of a wall do, share
  // their passes. A cut through the common source list took one for each.
  using namespace physika::smoke;
  constexpr uint32_t active=1300, longest=5*emitSources+1;
  std::vector<uint32_t> counts(active);
  for (uint32_t row=0;row<active;++row) counts[row]=row%3 ? row%200 : 0;
  counts[700]=longest;
  std::vector<Walk> walks;
  for (uint32_t row=0;row<active;++row) if (counts[row]) walks.push_back({row,counts[row]});
  auto passes=emission(walks,active,false);
  std::vector<uint32_t> walked(active);
  uint32_t last=0, later=0;
  for (auto& e:passes) {
    if (!e.rows || e.rows>emitRows || !e.units) return 47;
    last=std::max(last,e.pass);
    later+=e.pass>0;
    for (uint32_t k=e.row;k<e.row+e.rows;++k) {
      auto row=e.pass ? walks.at(k).row : k;
      // A later pass holds nothing but tiles that have sources left.
      if (e.pass && counts[row]<=e.pass*emitSources) return 48;
      if (walked[row]!=std::min(counts[row],e.pass*emitSources)) return 49;
      walked[row]=std::min(counts[row],(e.pass+1)*emitSources);
    }
  }
  if (walked!=counts || last!=(longest-1)/emitSources) return 50;
  if (passes.size()-later!=3 || later>5*3) return 51;
  walks={{3,5000}};
  if (emission(walks,active,true).size()!=3 || !walks.empty()) return 52;
  return 0;
}
