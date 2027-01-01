// SPDX-License-Identifier: MIT OR Apache-2.0
// Small shot harness. Each input frame carries new markers and linear box tracks.
#include "core/grid.h"
#include "core/effects.h"
#include "gpu/device.h"
#include "motion.h"
#include "gpu/frame_storage.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>

using namespace physika;
using namespace physika::gpu;
using namespace physika::core;

using liquid::Box;
#include "solve.h"
#include "core/writer_lock.h"
#include <random>
static void advance(Device &device, FrameStorage &scratch, std::vector<Marker> &points, const std::vector<Box> &walls,
             float h, float viscosity, float duration, float density, uint32_t tick, std::vector<uint64_t> &ids, liquid::Cursor &cursor,const liquid::FlowBudget &flow,liquid::Capacity caps) {
  for (auto &b : walls) {
    for (float x:b)
      if (!std::isfinite(x) || std::abs(x)>100000) throw Error("liquid.input","Invalid liquid collider",
          "Check collider coordinates and velocities.");
    for (int a=0;a<3;++a)
      if (b[4+a]<=0) throw Error("liquid.input","Empty liquid collider",
          "Give each box a positive size on every axis.");

  }
  std::vector<std::unique_ptr<Buffer>> buffers;
  Chunks chunks;
  auto alloc=[&](size_t bytes, Memory m=Memory::device) -> Buffer& {
    return *buffers.emplace_back(device.allocate({bytes,m}));
  };
  auto upload=[&](const void *data,size_t bytes) {
    auto &b=alloc(bytes,Memory::upload);
    std::memcpy(b.mapped(),data,bytes);
    auto dst=alloc(bytes).view();
    chunks.push_back({"liquid.upload",1,{Copy{b.view(),dst},Barrier{}}});
    return dst;
  };
  uint32_t samples=std::max(caps.markers,caps.tiles*512);
  liquid::Interval interval(device,walls,h,duration,samples);
  auto &service=*interval.service;
  world::Storage storage(device,service.plan(),0);
  auto views=storage.views(0,0);
  Step step{views,views,chunks,[&](const View &v,ByteView src) {
    auto dst=v.pages.at(0);
    if (src.size>dst.bytes) throw Error("liquid.input","Incomplete liquid collider data",
          "Re-export the liquid colliders.");
    dst.bytes=src.size;
    auto &b=alloc(src.size,Memory::upload);
    std::memcpy(b.mapped(),src.data,src.size);
    chunks.push_back({"liquid.upload",1,{Copy{b.view(),dst},Barrier{}}});
  }};
  Views shapes;
  for (auto &[hash,bytes]:interval.assets.all())
    shapes[hex(hash)]={{upload(bytes.data(),bytes.size())},bytes.size(),1,uint32_t(bytes.size())};
  service.bake(step,shapes);
  auto sweep=service.prepare(step,{interval.start,interval.end,duration,{}});
  auto &status=alloc(16,Memory::readback);
  auto required=sweep.required;
  required.bytes=16;
  chunks.push_back({"liquid.status",1,{Barrier{},Copy{required,status.view()},Barrier{}}});
  auto ready=device.executor().run(chunks,interval.end.ready,0,{});
  device.wait(ready.signal);
  device.executor().collect();
  chunks.clear();
  auto needs=static_cast<uint32_t*>(status.mapped());
  float travel;
  std::memcpy(&travel,needs+3,4);
  if (needs[0] || needs[1]>65536 || needs[2]>65536 || world::Sweep::subdivisions(travel)>128)
    throw Error("liquid.capacity","Liquid study exceeds collider capacity",
                "Use fewer colliders or reduce collider travel per frame.");
  auto flush=[&] {
    auto r=device.executor().run(chunks,device.completed(),0,{});
    device.wait(r.signal);
    device.executor().collect();
    chunks.clear();
  };
  std::vector<liquid::Load> loads(service.receivers().size());
  liquid::ParticleIds previous{ids.data(),ids.size()};
  liquid::Projection report{};
  auto rows=liquid::advance(scratch,points,step,service,flush,h,viscosity,duration,{0,0,-9.81f},world::Sweep::subdivisions(travel),travel,density,{0,0,-9.81f},loads,tick,previous,{},{},nullptr,&report,flow,nullptr,{}, {},nullptr,&cursor,nullptr,UINT64_MAX,caps);
  for (auto &load:loads) {
    std::cout<<"TRACTION "<<tick;
    for (int a=0;a<6;++a) std::cout<<" "<<load.liquidImpulse(a);
    std::cout<<"\n";
  }
  std::cout<<"PROJECTION "<<tick<<" "<<report.residual<<" "<<report.discarded<<"\n";
  std::vector<uint64_t> next;
  next.reserve(rows.size());
  for (auto row:rows) next.push_back(previous.at(tick,row));
  ids.swap(next);
}
void physika::liquid::study(const std::filesystem::path &input, const std::filesystem::path &output,
                            gpu::Session *session) {
  std::ifstream in(input,std::ios::binary);
  in.exceptions(std::ios::failbit|std::ios::badbit);
  namespace fs = std::filesystem;
  if (in.peek() == EOF || (fs::exists(output) && fs::equivalent(input, output)))
    throw Error("liquid.input", "Empty study or input reused as output",
                "Provide a nonempty study and a separate output path.");

  // A killed writer can leave a partial result. Only the process lock
  // controls admission. Each attempt owns a fresh staging directory.
  WriterLock lock(output, "liquid");
  struct Stage {
    fs::path dir, file;
    ~Stage() {
      std::error_code ignored;
      fs::remove(file, ignored);
      fs::remove(dir, ignored);
    }
  };
  fs::path dir;
  do {
    dir = output;
    dir += ".tmp." + std::to_string(std::random_device{}());
  } while (!fs::create_directory(dir));
  Stage stage{dir, dir / "result"};
  std::ofstream out(stage.file,std::ios::binary);
  out.exceptions(std::ios::failbit|std::ios::badbit);
  auto device=gpu::acquire(session);
  gpu::FrameStorage storage(*device), scratch(*device);
  const auto &limits=device->limits();
  Capacity caps;
  // This small binary stream declares no tank. Grow the original working
  // set into the remaining memory, checking each frame before reading it.
  constexpr uint64_t base=((1440ull+2*pressureDevice)<<20)+100ull*markerLimit+patchBytes+6ull*4096*face_slots*4;
  if(limits.budget<base || Capacity::markerRange(limits.binding_bytes,1024)<markerLimit ||
     Capacity::tileRange(limits.binding_bytes)<caps.tiles || limits.binding_bytes<patchBytes)
    throw capacityError("Insufficient device memory or binding range for liquid study");
  auto deviceFree=limits.budget-base+Capacity::gridBytes(caps.tiles,caps.markers,caps.markers,true);
  caps.extend(Capacity::tileRange(limits.binding_bytes),Capacity::markerRange(limits.binding_bytes,1024),
              [deviceFree](uint32_t tiles,uint32_t markers) {
    return 344ull*markers+Capacity::hostBytes(512ull*tiles,markers)<=(16ull<<30) &&
           352ull*(markers-markerLimit)+Capacity::gridBytes(tiles,markers,markers,true)<=deviceFree;
  });
  liquid::warm_liquid(storage);
  std::vector<Marker> points;
  std::vector<uint64_t> ids;
  liquid::Cursor cursor;
  uint32_t tick=0;
  while (in.peek()!=EOF) {
    float params[4];
    uint32_t counts[2];
    in.read(reinterpret_cast<char*>(params),sizeof(params));
    in.read(reinterpret_cast<char*>(counts),sizeof(counts));
    auto [h,nu,dt,density]=params;
    if (!(effects::liquid_voxel(h) && nu>=0 && nu<=1 && dt>0 && dt<=.1f && std::isfinite(density) && density>0)
        || !counts[1] || counts[1]>1024)
      throw Error("liquid.input","Invalid liquid study frame",
          "Check voxel size, density, frame interval and marker count.");
    if(points.size()+counts[0]>caps.markers || tick>=(1u<<31)-1)
      throw capacityError("Liquid study exceeds device or tick capacity");
    auto first=points.size();
    points.resize(first+counts[0]);
    if (points.empty()) throw Error("liquid.input","Empty liquid study",
          "Add a liquid source at the start of the bake.");
    std::vector<Box> walls(counts[1]);
    in.read(reinterpret_cast<char*>(points.data()+first),counts[0]*sizeof(Marker));
    in.read(reinterpret_cast<char*>(walls.data()),walls.size()*sizeof(Box));
    // The study format encodes a planar port as a swept slab. Collapse
    // its time strata onto their common normal plane before integration.
    FlowBudget flow;
    if(first<points.size() && points[first][7]>0) {
      auto &m=points[first];
      float speed=std::hypot(m[4],m[5],m[6]);
      if(!(speed>0)) throw stateError("Empty study inlet velocity");
      Vec3 direction{m[4]/speed,m[5]/speed,m[6]/speed};
      std::array<double,4> sum{};
      for(size_t i=first;i<points.size();++i) {
        auto &p=points[i];
        if(!(p[3]>0)) throw stateError("Invalid study inlet weight");
        for(int a=0;a<3;++a) sum[a]+=double(p[a])*p[3];
        sum[3]+=p[3];
      }
      auto &center=flow.plane.center;
      for(int a=0;a<3;++a) center[a]=float(sum[a]/sum[3]);
      double area=sum[3]*.125*h*h*h/(dt*speed);
      flow.plane.radius=float(std::sqrt(area/3.141592653589793));
      std::map<Vec3,float> rate;
      for(size_t i=first;i<points.size();++i) {
        auto &p=points[i];
        float offset=0;
        for(int a=0;a<3;++a) offset+=(p[a]-center[a])*direction[a];
        Vec3 start{};
        for(int a=0;a<3;++a) start[a]=p[a]-offset*direction[a];
        rate[start]+=p[3]/dt;
      }
      for(auto &[x,q]:rate)
        flow.prescribed.push_back({x[0],x[1],x[2],q,m[4],m[5],m[6],0});
      flow.rate=2*speed/h;
      points.resize(first);
    }
    // A sphere specified by area in the study stream is one bubble.
    // Solver births retain their own V/A through subsequent intervals.
    cursor.gas.resize(points.size());
    for(size_t i=first;i<points.size();++i) if(points[i][3]<0) {
      float area=-points[i][3];
      cursor.gas[i]=(4.f/3.f)*area*std::sqrt(area/3.14159265f);
    }
    ++tick;
    storage.begin_frame();
    scratch.begin_frame();
    ::advance(storage,scratch,points,walls,h,nu,dt,density,tick,ids,cursor,flow,caps);
    uint32_t count=uint32_t(points.size());
    out.write(reinterpret_cast<char*>(&count),4);
    out.write(reinterpret_cast<char*>(points.data()),count*sizeof(Marker));
  }
  out.close();
  fs::rename(stage.file, output);
}
