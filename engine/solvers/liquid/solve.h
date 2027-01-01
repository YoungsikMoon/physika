// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/grid.h"
#include "capacity.h"
#include "fragments.h"
#include "spray.h"
#include "coupling.h"
#include "contact.h"
#include "ports.h"
#include "solvers/smoke/module.h"
#include "gpu/device.h"
#include "gpu/frame_storage.h"
#include "module.h"
#include "world/module.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>

using namespace physika;
using namespace physika::gpu;
using namespace physika::core;
using physika::liquid::Marker;
namespace physika::liquid {

inline Error stateError(const char *message) {
  return Error("liquid.state",message,
               "Check source dimensions and velocities and reduce the frame interval.");
}

inline Error capacityError(const char *message) {
  return Error("liquid.capacity",message,
               "Increase the liquid voxel size or reduce the inflow or spray rate.");
}

struct FlowBox {
  Vec3 center;
  float normalSpeed;
  Vec3 size;
  uint32_t first;
  std::array<uint32_t,3> dimensions;
  uint32_t axis;
};
static_assert(sizeof(FlowBox)==48);
struct Balance {
  double admitted=0, rejected=0, drain=0, escape=0, work=0, error=0;
  uint64_t projections=0,iterations=0;
  double slip=0,blocked=0,full=0;
  void removed(const Marker &p) {
    if(p[0]==1) drain+=p[1];
    if(p[0]==2) escape+=p[1];
  }
};
struct FlowBudget {
  std::vector<FlowBox> boxes;
  std::vector<Marker> seeds;
  std::vector<Section> sections;
  bool reservoir=false;
  // Explicit quadrature in the study stream already specifies admitted
  // point fluxes in marker weights per second, without a receiving volume.
  std::vector<Marker> prescribed;
  Section plane{};
  void index(float h) {
    std::vector<Region> spans,tree;
    for(uint32_t i=0;i<boxes.size();++i) {
      auto &b=boxes[i];
      auto size=b.size;
      if(b.axis) size[b.axis-1]+=2*h;
      spans.push_back(region(b.center,size,i));
    }
    index_regions(tree,spans.data(),spans.size());
    auto leaves=std::move(boxes);
    auto origins=std::move(sections);
    boxes.clear();
    sections.clear();
    for(auto &r:tree) {
      if(r.skip) {
        boxes.push_back({r.lo,0,r.hi,r.skip,{},4});
        sections.push_back({});
      } else {
        reservoir |= !leaves[r.key].axis;
        boxes.push_back(leaves[r.key]);
        sections.push_back(origins[r.key]);
      }
    }
    sources=uint32_t(boxes.size());
  }
  uint32_t sources=0;
  float rate=0, speed=0;
  // A pressure source displaces resident water. Where the inlet
  // issues into air, the swept layer itself occupies the new volume.
  void supply(std::vector<Joint::Port> &ports,float dt,float h,const ProjectionRows *rows) const {
    if(!rate) return;
    ports.resize(seeds.size());
    auto tank=boxes.size()>sources && boxes.back().axis ? &boxes.back():nullptr;
    auto voxel=[&](Key p) {
      Key tile{tile_origin(p[0]),tile_origin(p[1]),tile_origin(p[2])};
      auto slot=rows->grid.tile_row(tile);
      return slot==absent ? absent:slot*512+cell(p[0],p[1],p[2]);
    };
    for(uint32_t j=0;j<sources;++j) {
      auto &f=boxes[j];
      if(!f.axis || f.axis==4) continue;
      int a=f.axis-1;
      auto stop=f.first+f.dimensions[0]*f.dimensions[1]*f.dimensions[2];
      for(uint32_t i=f.first;i<stop;++i) {
        auto &p=seeds[i];
        float speed=p[4+a];
        auto &port=ports[i];
        port.weight=p[3]*std::abs(speed)*dt/f.size[a];
        if(!rows || port.weight<transferMass) continue;
        // Map the quadrature point to its receiving control volume.
        // A closed plane cuts off centres on and beyond the plane.
        float direction=std::copysign(1.f,speed);
        float plane=(p[a]-.5f*direction*f.size[a])/h;
        Key key{};
        bool outside=false;
        for(int b=0;b<3;++b) {
          // At a tie choose the cell downstream of the port.
          key[b]=b==a ? int(direction*std::floor(direction*plane+.5f))
                      : int(std::floor(p[b]/h+.5f));
          if(!tank) continue;
          auto sides=tank->first>>(2*b);
          // Test the unsnapped section before a nearby wet centre
          // captures a patch beyond an open side. The transport sweep
          // still accounts for the packet and its exit exactly once.
          float pos=b==a ? p[b]-.5f*direction*f.size[b]:p[b];
          outside |= (!(sides&1) && pos<tank->center[b]) ||
                     (!(sides&2) && pos>tank->size[b]);
          if((sides&1) && key[b]*h<=tank->center[b]) ++key[b];
          if((sides&2) && key[b]*h>=tank->size[b]) --key[b];
        }
        if(outside) continue;
        auto v=voxel(key);
        if(v==absent || rows->index[v]==absent) continue;
        // A partial port can share a face with air. Only a freely
        // clearing jet leaves the whole atmospheric link untouched.
        auto face=v;
        port.normalCell=key[a];
        if(speed<0) {
          ++key[a];
          face=voxel(key);
        }
        if(face==absent) continue;
        auto mask=uint32_t(rows->wet[2*rows->index.size()+face]);
        if(rows->data[4*face+a]<0 && !(mask&(1u<<a))) continue;
        port.row=rows->index[v];
        port.speed=speed*(port.weight-port.blocked)/port.weight;
      }
    }
  }
  template<class Append>
  void inject(float dt,Vec3 gravity,const uint32_t *fill,const std::vector<Joint::Port> &ports,
              Balance &balance,Append append) const {
    auto release=[&](Marker seed,Section section,uint32_t column) {
      // Two centroids integrate the change in speed over a layer.
      int slices=gravity!=Vec3{} && seed[3]>=2*transferMass ? 2:1;
      Vec3 start{seed[0],seed[1],seed[2]};
      seed[3]/=slices;
      for (int k=0;k<slices;++k) {
        int quarter=slices==1 ? 2 : 2*k+1;
        if(column!=UINT32_MAX && (ports[column].mask & (1u<<quarter))) continue;
        auto part=seed;
        flight(part,start,section,gravity,dt*(quarter*.25f));
        append(part,start,quarter,Vec3{},column);
      }
    };
    for(auto seed:prescribed) {
      seed[3]*=dt;
      release(seed,plane,UINT32_MAX);
    }
    for (uint32_t j=0;j<sources;++j) {
      auto &f=boxes[j];
      if(f.axis==4) continue;
      uint32_t stop=f.first+f.dimensions[0]*f.dimensions[1]*f.dimensions[2];
      for (uint32_t i=f.first;i<stop;++i) {
        auto seed=seeds[i];
        if(f.axis) {
          int a=f.axis-1;
          auto &port=ports[i];
          seed[3]=port.weight;
          balance.blocked+=port.blocked;
          balance.rejected+=port.blocked;
          if(port.sealed || seed[3]<transferMass) {
            seed[3]-=port.blocked;
            balance.rejected+=seed[3];
            if(port.sealed) balance.full+=seed[3];
            continue;
          }
          seed[a]-=.5f*std::copysign(f.size[a],seed[4+a]);
          release(seed,sections[j],i);
          continue;
        }
        if(fill) seed[3]-=float(fill[2*i+1])+float(fill[2*i])*0x1p-32f;
        if (seed[3]>=transferMass) {
          Vec3 half{};
          for(int a=0;a<3;++a) half[a]=.5f*f.size[a]/f.dimensions[a];
          append(seed,{seed[0],seed[1],seed[2]},0,half,UINT32_MAX);
        }
      }
    }
  }
  // Births follow the last contact sweep. Restrict the entire scatter
  // disk, including the opposite donor recoil, to the available water side.
  float birthRadius(const Marker &p,float skin) const {
    if (boxes.size()==sources || !boxes.back().axis) return skin;
    const auto &tank=boxes.back();
    for(int a=0;a<3;++a) {
      auto sides=tank.first>>(2*a);
      if (sides&1) skin=std::min(skin,p[a]-tank.center[a]);
      if (sides&2) skin=std::min(skin,tank.size[a]-p[a]);
    }
    return std::max(0.f,skin);
  }
  int outlet(const Marker &p) const {
    for (size_t j=sources;j<boxes.size();++j) {
      const auto &f=boxes[j];
      bool inside=true;
      for(int a=0;a<3;++a)
        inside &= f.axis ? p[a]>=f.center[a] && p[a]<=f.size[a]
                         : std::abs(p[a]-f.center[a])<=.5f*f.size[a];
      if(inside!=bool(f.axis)) return f.axis ? 2:1;
    }
    return 0;
  }
  bool refill(Marker &p,Marker &packet,float capacity,float h,float distance) const {
    auto full=p, rest=packet;
    if(!fillParcel(full,rest,capacity,h,distance)) return false;
    // A drain can be thinner than the displacement. Check the whole
    // span from the downstream parcel to the new upstream endpoint.
    auto &end=rest[3]>0 ? rest:packet;
    for(size_t j=sources;j<boxes.size();++j) {
      auto &f=boxes[j];
      if(f.axis) {
        // The shifts are monotone on each axis. Only their normal
        // components consume clearance against a closed tank side.
        for(int a=0;a<3;++a) {
          auto sides=f.first>>(2*a);
          // Subtract the plane first, as in the device contact query.
          float lo=std::min(p[a],end[a])-f.center[a];
          float hi=f.size[a]-std::max(p[a],end[a]);
          if(lo<((sides&1) ? .22f*h:0.f) || hi<((sides&2) ? .22f*h:0.f)) return false;
        }
      } else if(refillCrossesDrain(p,full,packet,rest,f.center,f.size)) return false;
    }
    p=full;
    packet=rest;
    return true;
  }
};

struct Config {
  uint32_t op, count, mask, cells;
  float h, dt, diffusion, density;
  float gx,gy,gz,duration;
  float contactDt;
  uint32_t fieldCount, apic;
  Whitewater water;
  uint32_t sources, boxes;
  float elapsed, inverseCapillary;
  uint32_t receivers;
  float relaxation;
};

using Load=world::PressureLoad;

struct Rim {
  uint64_t key;
  float sample() {
    return uniform(key);
  }
  float neck() { return .5f+.5f*sample(); }
};

// Rows of the velocity Jacobian in grid coordinates, in donor order.
using Affine = std::array<Vec3,3>;

struct Projection {
  float residual, discarded;
};

struct Path { Vec3 dx{},turn{}; Twist twist{}; Quat rotation{}; float retired=0; };
static_assert(sizeof(Path)==20*sizeof(float));

template<class Alloc,class Pose>
inline void contacts(Step &step,const world::Colliders &service,const std::function<void()> &flush,
                     Alloc &alloc,float h,const FlowBudget &flows,uint32_t n,Pages &p,
                     float span,int samples,bool birth,Pose pose,world::ContactExchange exchange={},
                     Page counterPage={},Buffer *shareCount=nullptr,uint32_t types=0,
                     const std::function<void()> &collect={}) {
    p[12]=alloc(48*markerCapacity(n)+4).view();
    if(p[13].bytes<28*markerCapacity(n)) p[13]=alloc(28*markerCapacity(n)).view();
    auto &chunks=step.chunks;
    auto &counter=alloc(4,Memory::readback);
    auto readCount=[&](Page src) {
      if(exchange.loads.bytes && shareCount)
        chunks.push_back({"liquid.hitCount",1,{Copy{counterPage,shareCount->view()},Barrier{}}});
      chunks.push_back({"liquid.trapped",1,{Copy{src,counter.view()},Barrier{}}});
      flush();
      if(collect) collect();
      return *static_cast<const uint32_t*>(counter.mapped());
    };
    world::ContactBounds bounds;
    if(flows.boxes.size()>flows.sources && flows.boxes.back().axis) {
      auto &tank=flows.boxes.back();
      bounds={tank.center,tank.size,tank.first};
    }
    for (int j=0;j<=samples;++j) {
      bounds.interval=j<samples ? span/samples : 0;
      bounds.elapsed=j>0 ? span/samples : 0;
      float fraction=pose(j,bounds.interval);
      using Inlet=world::ContactExchange::Inlet;
      exchange.inlet=!birth ? Inlet::none : j==0 ? Inlet::start : j==samples ? Inlet::end : Inlet::none;
      service.project(step,fraction,.22f*h,n,p[3],p[22],p[12],p[13],p[14],readCount,bounds,exchange);
      Config c{};
      c.op=j==samples ? 9 : 10;
      c.h=h;
      c.fieldCount=birth && j==0;
      c.water.types=types;
      if(types&1) c.mask=uint32_t(p[2].bytes/8)-1;
      c.count=n;
      c.dt=span;
      c.contactDt=span/samples;
      c.elapsed=span*float(j)/samples;
      c.sources=flows.sources;
      c.boxes=uint32_t(flows.boxes.size());
      auto &params=alloc(sizeof(c),Memory::upload);
      std::memcpy(params.mapped(),&c,sizeof(c));
      p[0]=params.view();
      Dispatch d{"liquid_step",liquidGroups(n),p};
      chunks.push_back({"liquid.contact",n,{d,Barrier{}}});
    }
}

// Keep marker lineage, the frame's reference poses and the
// subdivision clock across rigid boundaries. Jolt owns the motion.
struct Cursor {
  std::vector<float> gas;  // cubic metres, in current marker order
  std::vector<Path> endpoint;
  std::vector<Id> receivers;
  std::vector<uint32_t> rows;
  std::vector<Mobility> origin;
  uint32_t issued=0;
  int steps=0, accepted=0;
  Transport transport{};
  // Birth ordinal of each inlet column's unfinished parcel this frame.
  std::vector<uint32_t> parcels;
  // Drains and births preserve order, but can change every row number.
  static size_t parcelRow(const std::vector<uint32_t> &slots,uint32_t id) {
    if(id==UINT32_MAX) return slots.size();
    auto it=std::lower_bound(slots.begin(),slots.end(),id);
    return it!=slots.end() && *it==id ? size_t(it-slots.begin()):slots.size();
  }
  // An in-memory pause keeps only the running sums and motion since
  // the last rigid boundary. Disk checkpoints still end at whole ticks.
  struct Pause {
    int next;
    uint32_t types;
    std::vector<Load> loads;
    std::vector<Path> path;
    Vector velocity;
  };
  std::optional<Pause> pause;
};

// Return pre-compaction row numbers so the world can preserve particle IDs.
inline std::vector<uint32_t> advance(gpu::FrameStorage &device, std::vector<Marker> &points, Step &step,
             const world::Colliders &service, const std::function<void()> &flush,
             float h, float viscosity, float duration, Vec3 gravity, uint32_t subdivisions, float wallTravel,
             float density, Vec3 ambient, std::vector<Load> &loads, uint64_t tick, ParticleIds ids, Whitewater water={},
             const world::FluidFields &external = {}, std::vector<Affine> *affine=nullptr, Projection *report=nullptr,
             const FlowBudget &flows={},Balance *ledger=nullptr,
             std::vector<Mobility> bodies={},const std::vector<smoke::Receiver> &other={},
             std::vector<std::vector<smoke::WaterLoad>> *intervals=nullptr,
             Cursor *cursor=nullptr,smoke::Feedback *frame=nullptr,
             uint64_t hostAvailable=UINT64_MAX,Capacity caps={},
             std::optional<LiquidTimesteps> timing={},
             const std::function<bool(int)> &progress={},unsigned threads=1) {
  const auto tileLimit=caps.tiles;
  std::vector<float> initialGas;
  auto &gas=cursor ? cursor->gas:initialGas;
  gas.resize(points.size());
  int rigidSteps=frame ? int(frame->substeps):1;
  int boundary=frame ? int(frame->boundary):0;
  Balance ignored;
  auto &balance=ledger ? *ledger:ignored;
  float speed=0;
  auto &chunks=step.chunks;
  // Calibrate the falling-drop size once for the take, as playback
  // does. Animated forces change flight, never reassemble daughters.
  float reference=std::hypot(ambient[0],ambient[1],ambient[2]);
  float inverseCapillary=std::sqrt(density*reference/.072f);
  uint32_t seeds=uint32_t(flows.seeds.size());
  if (affine) affine->resize(points.size());
  // Validate input at each boundary, including newly emitted markers
  // and APIC derivatives from the preceding interval.
  for (size_t i=0;i<points.size();++i) {
    const auto &p=points[i];
    if (p[3]==0) throw stateError("Invalid liquid weight");
    if(!std::isfinite(gas[i]) || (p[3]<0 ? gas[i]<=0 : gas[i]!=0))
      throw stateError("Invalid liquid gas volume");
    if (p[3]>0 && p[3]<transferMass)
      throw Error("liquid.transfer","Liquid marker below momentum resolution",
                  "Increase source volume or reduce the voxel size.");
    for (float x:p)
      if (!std::isfinite(x) || std::abs(x)>100000) throw stateError("Invalid marker");
    if(boundary && !affine) continue;
    Vec3 bound{std::abs(p[4]),std::abs(p[5]),std::abs(p[6])};
    // Each face offset in the APIC stencil is at most one cell per
    // axis. Even stationary donors can impart motion to their peers.
    if (affine && p[3]>0 && p[7]==0)
      for (int a=0;a<3;++a) {
        const auto &row=(*affine)[i][a];
        bound[a]+=std::abs(row[0])+std::abs(row[1])+std::abs(row[2]);
        if (!std::isfinite(bound[a])) throw stateError("Invalid liquid gradient");
      }
    // Detached parcels need contact samples but no pressure solves.
    if (p[3]>0 && p[7]==0) speed=std::max({speed,bound[0],bound[1],bound[2]});
  }
  // Choose the frame clock once. Projected travel is checked on
  // each sweep, including after an impact or release.
  bool resume=cursor && cursor->pause;
  bool first=!boundary && !resume;
  int steps=first ? 1:cursor->steps;
  if(first) {
    float acceleration=std::hypot(gravity[0],gravity[1],gravity[2]);
    if (!((duration>0 || (!tick && duration==0 && points.empty())) && duration<=.1f))
      throw Error("liquid.interval","Invalid liquid frame interval",
                  "Use a positive frame interval of at most 0.1 seconds.");
    if (subdivisions>128)
      throw Error("liquid.interval","Liquid collider sweep requires too many subdivisions",
                  "Reduce collider travel per frame or increase the voxel size.");
    if (acceleration>100000)
      throw Error("liquid.input","Liquid gravity exceeds the acceleration limit",
                  "Reduce gravity to at most 100000 m/s^2.");
    // Lagrangian transport can cross cells between pressure solves.
    float kick=external.maxGuideSpeed+external.maxAcceleration*duration;
    // A flux inlet may be the first water in the tank.
    if(timing) speed=std::max(speed,flows.speed);
    float travel=(speed+kick+acceleration*duration)*duration/h;
    // Even a stationary surface supports gravity waves. Resolve the
    // shortest grid wave (k = pi/h, omega^2 <= |g| k) in at least
    // eight samples per period, independently of the transport bound.
    float waves=4*duration*std::sqrt(acceleration/(3.14159265f*h));
    int clock=frame ? int(replaySteps(*frame)) : rigidSteps;
    auto transport=timing ? transportSteps(travel,clock,*timing) : Transport{.5f*travel,0};
    // A stratum must not empty and refill multiple times between samples.
    float base=std::max(waves,flows.rate*duration);
    float required=std::max(transport.steps,base);
    if (!(required<=128)) throw Error("liquid.interval","Liquid motion requires too many subdivisions",
          "Reduce the frame interval or increase the liquid voxel size.");
    steps=std::max(1,int(std::ceil(required)));
    steps=std::max(steps,int(subdivisions));
    // End a pressure interval at every rigid boundary. Only impulses
    // from accepted intervals can enter friction, contact or fracture.
    // A later domain must not average a prior grid's kicks across
    // several drifts. Resolve the same opening and closing impulses
    // as Jolt without changing the clock of the incident water.
    steps=((steps+clock-1)/clock)*clock;
    if(cursor) cursor->transport=transport;
    // Only extra subdivisions should change how a layer is sampled.
    // One fewer replay interval would still meet all automatic bounds.
    if(cursor && timing && flows.rate>0 &&
       steps-clock>=std::max({1.f,base,.5f*travel,float(subdivisions)}))
      cursor->parcels.assign(seeds,UINT32_MAX);
    // The 128 bound applies to required water motion above. Extra
    // boundaries requested by the rigid clock only shorten intervals.
  }
  const float committed=float(boundary)/rigidSteps;
  // Keep the original row for checkpoint identity while slots are reused
  // after each contact sweep. Only actual births spend marker capacity.
  std::vector<uint32_t> slots;
  if(!first) slots=std::move(cursor->rows);
  else {
    slots.resize(points.size());
    for (uint32_t i=0;i<slots.size();++i) slots[i]=i;
  }
  // Births rebuild the shared sweep and can reorder all receivers.
  // Start the correction bound from the newly published poses.
  if(cursor && (first || cursor->receivers!=service.receivers())) {
    cursor->origin=bodies;
    cursor->receivers=service.receivers();
  }
  uint32_t issued=first ? uint32_t(slots.size()):cursor->issued;
  float dt=duration/steps;
  if(intervals) intervals->resize(steps);
  auto response=[&](const Load *measured,float fraction) {
    // Previous grids have already supplied this interval. Include
    // just the overlap since the last rigid step, never a frame mean.
    auto prior=other;
    for(auto grid=frame ? frame->preceding:nullptr;grid;grid=grid->preceding) {
      int n=int(grid->intervals.size());
      for(int j=boundary*(n/rigidSteps);j<(boundary+1)*(n/rigidSteps);++j) {
        auto &part=grid->intervals[j];
        float overlap=std::clamp(fraction*n-j,0.f,1.f);
        for(size_t i=0;i<part.size();++i) for(int a=0;a<3;++a) {
          prior[i].impulse[a]+=overlap*part[i].impulse[a];
          prior[i].moment[a]+=overlap*part[i].moment[a];
        }
      }
      // Integrate the very same two kicks as rigid replay over the
      // current domain's interval. Clocks need not divide each other.
      // The response below projects out the constrained components.
      if(!grid->hits.empty() && fraction>committed) {
        double end=(double(fraction)*rigidSteps-boundary)*grid->drifts;
        double width=double(rigidSteps)*grid->drifts/steps;
        auto overlap=[&](uint32_t drift) { return std::clamp((end-drift)/width,0.,1.); };
        auto count=grid->hits.size()/grid->drifts;
        for(uint32_t j=0;j<grid->drifts && j<end;++j) {
          double before=overlap(j),after=overlap(j+1);
          for(size_t k=0;k<count;++k) {
            auto &hit=grid->hits[j*count+k];
            auto &r=prior[hit.receiver];
            auto kick=[&](int a) { return float(before*hit.total[a]+(after-before)*hit.late[a]); };
            for(int a=0;a<3;++a) {
              r.impulse[a]+=kick(a);
              r.moment[a]+=kick(a+3);
            }
          }
        }
      }
    }
    return recoil(bodies,measured,prior,1,gravity,(fraction-committed)*duration);
  };
  std::vector<std::unique_ptr<Buffer>> buffers;
  auto alloc=[&](size_t bytes, Memory m=Memory::device) -> Buffer& {
    return *buffers.emplace_back(device.allocate({bytes,m}));
  };
  auto prefix=[](Buffer &buffer,size_t bytes) {
    auto page=buffer.view();
    page.bytes=bytes;
    return page;
  };
  struct Transfer { Buffer *source=nullptr; Page dst{}; };
  auto upload=[&](const void *data,size_t bytes,Transfer *reuse=nullptr,size_t reserve=0) {
    Transfer once;
    auto &copy=reuse ? *reuse:once;
    if(!copy.source) {
      auto size=std::max(bytes,reserve);
      copy={&alloc(size,Memory::upload),prefix(alloc(size),bytes)};
    }
    std::memcpy(copy.source->mapped(),data,bytes);
    chunks.push_back({"liquid.upload",1,{Copy{prefix(*copy.source,bytes),copy.dst},Barrier{}}});
    return copy.dst;
  };
  // Use the committed piece centre and orientation as the origin of
  // mobile motion. The pressure increment only changes end velocity.
  // Jolt kicks before drifting. Sweep along that same segment using
  // the accepted end velocity throughout each transport interval.
  auto &origin=cursor ? cursor->origin:bodies;
  int start=boundary*(steps/rigidSteps);
  std::vector<Path> path;
  Vector initial;
  if(resume) {
    auto &p=*cursor->pause;
    start=p.next;
    water.types=p.types;
    loads=std::move(p.loads);
    path=std::move(p.path);
    initial=std::move(p.velocity);
    cursor->pause.reset();
  } else {
    path.resize(bodies.size());
    initial=response(loads.data(),committed);
  }
  Vector final=initial;
  Vector impact;
  auto length=[](const float *v){return std::hypot(v[0],v[1],v[2]);};
  auto correct=[&](float t,const Vector &velocity,float interval=0,Transfer *reuse=nullptr) {
    if(path.empty()) return;
    auto sample=path;
    float reach=0;
    for(size_t i=0;i<sample.size();++i) {
      auto &r=sample[i];
      if(bodies[i].retired) {
        r.retired=1;
        continue;
      }
      r.twist=velocity[i];
      const auto &body=bodies[i];
      if(body.followsDrift()) {
        r.rotation=body.orientation;
        for(int a=0;a<3;++a) {
          r.dx[a]+=body.center[a]+dt*t*(body.linear[a]+final[i][a]);
          r.turn[a]+=dt*t*(body.angular[a]+final[i][a+3]);
          r.twist[a]+=body.linear[a];
          r.twist[a+3]+=body.angular[a];
        }
      }
      // Contact queries also inspect the next point on this segment.
      auto bound=[&](Vec3 dx,Vec3 turn) {
        for(int a=0;a<3;++a) {
          if(body.followsDrift()) dx[a]-=origin[i].center[a];
          dx[a]+=interval*r.twist[a];
          turn[a]+=interval*r.twist[a+3];
        }
        // The maximum chord of a rotation is at most twice the
        // closer quaternion distance, including a change of sign.
        float minus=0,plus=0;
        for(int a=0;a<4;++a) {
          float x=body.orientation[a],y=origin[i].orientation[a];
          minus+=(x-y)*(x-y);
          plus+=(x+y)*(x+y);
        }
        return length(dx.data())+body.radius*(length(turn.data())+2*std::sqrt(std::min(minus,plus)));
      };
      reach=std::max(reach,bound(r.dx,r.turn)+interval*(length(r.twist.data())+
                     body.radius*length(r.twist.data()+3)));
    }
    if(cursor && t==1 && !interval && !reuse) cursor->endpoint=sample;
    service.correction(upload(sample.data(),sample.size()*sizeof(Path),reuse),reach);
  };
  // Even with zero boxes, Metal requires one complete element at binding 28.
  auto flowBoxes=[&]() {
    return flows.boxes.empty() ? alloc(sizeof(FlowBox)).view()
                               : upload(flows.boxes.data(),flows.boxes.size()*sizeof(FlowBox));
  };
  // Immutable parameters stay mapped until the submission retires.
  // Bind them directly instead of issuing a copy and barrier per pass.
  auto parameters=[&](const Config &c) {
    auto &b=alloc(sizeof(c),Memory::upload);
    std::memcpy(b.mapped(),&c,sizeof(c));
    return b.view();
  };
  struct Reset {
    const world::Colliders &service;
    ~Reset(){service.correction({},0);}
  } reset{service};
  std::vector<size_t> mobileRows;
  for(size_t i=0;i<bodies.size();++i) if(bodies[i].inverseMass) mobileRows.push_back(i);
  bool mobile=!mobileRows.empty();
  const bool fixed=steps>rigidSteps && !mobile && !loads.empty() && wallTravel==0 &&
      std::none_of(bodies.begin(),bodies.end(),[](auto &b){return b.followsDrift();});
  std::vector<Key> covered;
  std::array<std::unique_ptr<Buffer>,3> wallPages;
  std::vector<smoke::WaterHit> pending;
  if(frame) {
    if(!resume) frame->hits.assign(frame->drifts*mobileRows.size(),{});
    pending.resize(frame->hits.size());
    for(size_t j=0;j<frame->hits.size();++j) {
      auto row=mobileRows[j%mobileRows.size()];
      frame->hits[j].id=other[row].id;
      frame->hits[j].receiver=uint32_t(row);
    }
  }
  // One hit directory per sweep. Copy only its populated prefix at
  // the marker readback fence, before recycling any of the pages.
  Buffer *shares=nullptr,*times=nullptr;
  using Timed=world::TimedImpulse;
  const auto timeBytes=pending.size()*sizeof(Timed);
  auto readTimes=[&] {
    if(!times) return;
    auto data=static_cast<const Timed*>(times->mapped());
    for(size_t k=0;k<mobileRows.size();++k) for(uint32_t j=0;j<frame->drifts;++j) {
      auto &src=data[k*frame->drifts+j];
      auto &dst=pending[j*mobileRows.size()+k];
      for(int a=0;a<6;++a) {
        dst.total[a]+=src[a];
        dst.late[a]+=src[6+a];
      }
    }
  };
  struct FullPage {};
  bool split=false;
  std::vector<ContactShare> drained;
  WallReactions walls;
  uint64_t wallRoom=caps.wallBudget;
  auto prescribed=[&](const ContactShare &hit) {
    if(!walls.take(hit)) return false;
    if(walls.pairs.size()>caps.wallPairs+wallRoom/WallReactions::nodeBytes)
      throw capacityError("Not enough host memory for mixed wall reactions");
    return true;
  };
  uint32_t hitCount=0;
  // A packet and the bulk use the same contact integration. A newly
  // delivered centroid only travels for its own fraction of the step.
  auto sweep=[&](int s,float portion,uint32_t n,float maximum,Pages &p,Page reaction,
                 Buffer *contactLoad,uint32_t order=0) {
    auto loadBytes=reaction.bytes;
    Buffer *shareCount=nullptr;
    Page counterPage{};
    uint32_t shareCapacity=0;
    shares=times=nullptr;
    hitCount=0;
    drained.clear();
    if(reaction.bytes && mobile) {
      // The counter rides the existing sweep fence. Read back just
      // the populated prefix together with the marker output.
      struct Header { uint32_t mobile; Vec3 arm; std::array<float,4> q; };
      static_assert(sizeof(Header)==32);
      std::vector<uint32_t> directory(4+8*bodies.size()+timeBytes/4);
      directory[1]=frame ? frame->drifts:0;
      directory[2]=rigidSteps;
      directory[3]=boundary;
      uint32_t index=0;
      for(size_t i=0;i<bodies.size();++i) {
        Header entry{bodies[i].inverseMass>0 ? ++index:0,bodies[i].arm,bodies[i].orientation};
        std::memcpy(directory.data()+4+8*i,&entry,sizeof entry);
      }
      shareCapacity=2*uint32_t(markerCapacity(n));
      auto bytes=4*directory.size();
      auto page=alloc(reaction.bytes+bytes+shareCapacity*sizeof(ContactShare)).view();
      auto &staging=alloc(bytes,Memory::upload);
      std::memcpy(staging.mapped(),directory.data(),bytes);
      auto header=page;
      header.offset+=reaction.bytes;
      header.bytes=bytes;
      auto old=page;
      old.bytes=reaction.bytes;
      chunks.push_back({"liquid.hitSetup",1,{Copy{reaction,old},Copy{staging.view(),header},Barrier{}}});
      reaction=page;
      shareCount=&alloc(4,Memory::readback);
      counterPage=header;
      counterPage.bytes=4;
    }
    float span=portion*dt;
    // Account for motion of the wall that redirects a marker and
    // of the next obstacle. Rounding the rate up to whole grid cells
    // here used to require ten extra queries even in a static tank.
    float relative=maximum*span/h;
    float extra=0;
    for(size_t i=0;i<bodies.size();++i) if(bodies[i].followsDrift())
      for(auto v:{initial[i],final[i]}) {
        for(int a=0;a<3;++a) {
          v[a]+=bodies[i].linear[a];
          v[a+3]+=bodies[i].angular[a];
        }
        extra=std::max(extra,length(v.data())+bodies[i].radius*length(v.data()+3));
      }
    relative+=2*std::max(span*extra/h,wallTravel*portion/steps);
    if (!(relative<=256)) throw Error("liquid.interval","Projected liquid travel exceeds the contact budget",
        "Reduce the frame interval or increase the voxel size.");
    int samples=std::max(1,int(std::ceil(relative/.22f)));
    // A marker can write one mobile share plus force and moment
    // for each of two prescribed walls. On a full page repeat the
    // interval in batches, keeping the same poses and time step.
    uint32_t batch=split && shareCapacity ? shareCapacity/5:UINT32_MAX;
    auto collect=[&] {
      if(!shareCount) return;
      auto count=*static_cast<const uint32_t*>(shareCount->mapped());
      if(count>shareCapacity) {
        if(!split && bodies.size()>mobileRows.size()) throw FullPage{};
        throw Error("liquid.coupling","Liquid contact record limit exceeded","Reduce the frame interval.");
      }
      if(!split || !count) return;
      auto records=reaction;
      records.offset+=128*bodies.size()+16+timeBytes;
      records.bytes=count*sizeof(ContactShare);
      if(!shares) {
        drained.reserve(shareCapacity);
        shares=&alloc(shareCapacity*sizeof(ContactShare),Memory::readback);
      }
      chunks.push_back({"liquid.shares",1,{Copy{records,prefix(*shares,records.bytes)},Barrier{}}});
      uint32_t zero=0;
      step.upload(View{{counterPage},1,4,1},{&zero,sizeof zero});
      flush();
      auto data=static_cast<const ContactShare*>(shares->mapped());
      for(uint32_t i=0;i<count;++i) if(!prescribed(data[i])) {
        if(drained.size()==shareCapacity)
          throw Error("liquid.coupling","Liquid contact record limit exceeded","Reduce the frame interval.");
        drained.push_back(data[i]);
      }
    };
    contacts(step,service,flush,alloc,h,flows,n,p,span,samples,portion!=1,
             [&](int j,float interval) {
      float fraction=float(s*samples+j)/(steps*samples);
      if (portion!=1) fraction=(s+1-portion*(1-float(j)/samples))/steps;
      if(!path.empty()) {
        float t=1-portion*(1-float(j)/samples);
        correct(t,final,interval);
      }
      return fraction;
    },{p[4],reaction,density*h*h*h/8,shareCapacity,{},uint32_t(pending.size()),order,batch},
       counterPage,shareCount,portion==1 ? water.types:0,collect);
    if(shareCount) {
      hitCount=split ? uint32_t(drained.size()):*static_cast<const uint32_t*>(shareCount->mapped());
      if(hitCount) {
        auto records=reaction;
        records.offset+=128*bodies.size()+16;
        if(timeBytes) {
          records.bytes=timeBytes;
          times=&alloc(timeBytes,Memory::readback);
          chunks.push_back({"liquid.time",1,{Copy{records,times->view()},Barrier{}}});
          records.offset+=timeBytes;
        }
        if(!split) {
          records.bytes=hitCount*sizeof(ContactShare);
          shares=&alloc(records.bytes,Memory::readback);
          chunks.push_back({"liquid.shares",1,{Copy{records,shares->view()},Barrier{}}});
        }
      }
    }
    if(contactLoad) {
      reaction.bytes=loadBytes;
      chunks.push_back({"liquid.contactLoad",1,{Copy{reaction,contactLoad->view()},Barrier{}}});
    }
  };
  // The module already opened the arena on entry, even at a nonzero
  // rigid boundary. Recycle only after a submission used its buffers.
  auto recycle=[&] {
    if(buffers.empty()) return;
    buffers.clear();
    device.begin_frame();
  };
  std::vector<uint8_t> contact;
  std::vector<float> clearance;
  bool refining=cursor && !cursor->parcels.empty();
  struct Column { uint32_t index; float distance; };
  std::vector<Column> columns;
  std::vector<Joint::Port> ports;
  struct BlockedPort {};
  auto resolve=[&](int s,std::vector<Marker> &packets,const uint32_t *occupancy,
                   Buffer *bulkLoad,auto preserve) {
    std::vector<Load> end;
    std::vector<ContactShare> hits;
    if(bulkLoad) {
      auto data=static_cast<const Load*>(bulkLoad->mapped());
      end.assign(data,data+loads.size());
      if(hitCount) {
        readTimes();
        if(split) hits.swap(drained);
        else {
          auto records=static_cast<const ContactShare*>(shares->mapped());
          hits.reserve(hitCount);
          for(uint32_t i=0;i<hitCount;++i)
            if(!prescribed(records[i])) hits.push_back(records[i]);
        }
      }
    }
    // Recycle the solver scratch only after reading back all donor
    // state. Batch equal crossing times to sample moving walls at the
    // correct poses, including initial clearance at the upstream face.
    struct Batch {
      std::vector<Marker> markers;
      std::vector<Vec3> start,velocity,half;
      std::vector<uint32_t> column;
      float maximum=0;
    };
    std::array<Batch,4> incoming;
    bool reproject=false;
    // All batches sweep the same wall trajectory. Apply their combined
    // recoil once, so neither batch size nor stratum order changes it.

    auto submit=[&](int quarter) {
      auto &batch=incoming[quarter];
      uint32_t n=uint32_t(batch.markers.size());
      if (!n) return;
      preserve();
      recycle();
      Pages p(30,alloc(16).view());
      p[3]=upload(batch.start.data(),12*n);
      p[4]=upload(batch.markers.data(),32*n);
      p[14]=alloc(12*n).view();
      p[22]=upload(batch.velocity.data(),12*n);
      p[28]=flowBoxes();
      // Quarter zero fills a reservoir in place, with no inlet flight.
      Page reaction{};
      Buffer *contactLoad=nullptr;
      if(quarter && !loads.empty()) {
        if(end.empty()) end=loads;
        auto bytes=end.size()*sizeof(Load);
        reaction=upload(end.data(),bytes);
        contactLoad=&alloc(bytes,Memory::readback);
      }
      sweep(s,quarter*.25f,n,batch.maximum,p,reaction,contactLoad);
      auto &out=alloc(32*n,Memory::readback);
      chunks.push_back({"liquid.inlet",n,{Copy{p[4],out.view()},Barrier{}}});
      // Reuse the final contact sample's distance to the nearest body.
      // A projected endpoint has insufficient clearance for a refill.
      Buffer *distance=nullptr;
      if(refining) {
        auto field=p[12];
        field.offset+=40*n;
        field.bytes=4*n;
        distance=&alloc(field.bytes,Memory::readback);
        chunks.push_back({"liquid.inletClearance",n,{Copy{field,distance->view()},Barrier{}}});
      }
      flush();
      if(contactLoad) std::memcpy(end.data(),contactLoad->mapped(),end.size()*sizeof(Load));
      std::vector<uint32_t> remap(hitCount ? n:0,UINT32_MAX);
      auto result=static_cast<const Marker*>(out.mapped());
      auto gaps=distance ? static_cast<const float*>(distance->mapped()):nullptr;
      for (uint32_t j=0;j<n;++j) {
        bool blocked=!result[j][3] && !result[j][0];
        // A reservoir can only replenish the stratum it measured.
        // A wall clearing the centre beyond that cell would repeatedly
        // empty the same slot even without any discharge.
        if(tick && !quarter && result[j][3]) for(int a=0;a<3;++a) {
          float delta=result[j][a]-batch.start[j][a];
          blocked |= delta < -batch.half[j][a] || delta>=batch.half[j][a];
        }
        if(blocked) {
          balance.rejected+=batch.markers[j][3];
          if(quarter && batch.column[j]!=UINT32_MAX) {
            balance.blocked+=batch.markers[j][3];
            auto &port=ports[batch.column[j]];
            if(port.row!=absent) {
              port.blocked+=batch.markers[j][3];
              port.mask|=1u<<quarter;
              reproject=true;
            }
          }
          continue;
        } else {
          balance.admitted+=batch.markers[j][3];
          if(!result[j][3]) balance.removed(result[j]);
        }
        // An admitted packet can leave the domain after a hit. Keep
        // its exit mass until the common impulse has been resolved.
        if(hitCount) remap[j]=uint32_t(points.size()+packets.size());
        packets.push_back(result[j]);
        if(refining) columns.push_back({batch.column[j],gaps[j]});
      }
      if(hitCount) {
        readTimes();
        auto records=split ? drained.data():static_cast<const ContactShare*>(shares->mapped());
        for(uint32_t i=0;i<hitCount;++i) {
          auto hit=records[i];
          if(prescribed(hit)) continue;
          if(hit.kind()==ContactShare::refund) {
            hit.marker=remap.at(hit.marker);
            if(hit.marker==UINT32_MAX) throw stateError("Rejected inlet produced a contact");
          }
          hits.push_back(hit);
        }
      }
      batch.markers.clear();
      batch.start.clear();
      batch.velocity.clear();
      batch.half.clear();
      batch.column.clear();
      batch.maximum=0;
    };
    flows.inject(dt,gravity,occupancy,ports,balance,
        [&](Marker marker,Vec3 start,int quarter,Vec3 half,uint32_t column) {
      auto &batch=incoming[quarter];
      if(quarter || refining) batch.column.push_back(column);
      Vec3 velocity{};
      for (int a=0;a<3;++a) {
        if(quarter) velocity[a]=(marker[a]-start[a])/(dt*(quarter*.25f));
        marker[a]=start[a];
      }
      batch.maximum=std::max(batch.maximum,std::hypot(velocity[0],velocity[1],velocity[2]));
      batch.markers.push_back(marker);
      batch.start.push_back(start);
      if (!quarter) batch.half.push_back(half);
      batch.velocity.push_back(velocity);
      if (batch.markers.size()==65536) submit(quarter);
    });
    for(int q=0;q<=3;++q) submit(q);
    // The same sweep tests the actual crossing pose for both the flux
    // and its carriers. If a solid covered a wet opening, remove those
    // quadrature points and repeat before committing any wall impulse.
    if(reproject) throw BlockedPort{};
    if(!end.empty()) {
      Wrenches load(loads.size());
      for(size_t i=0;i<load.size();++i) for(int a=0;a<6;++a)
        load[i][a]=end[i].liquidImpulse(a,loads[i]);
      std::vector<double> scale(load.size(),1);
      if(!hits.empty()) {
        auto marker=[&](uint32_t row)->Marker& {
          return row<points.size() ? points[row] : packets[row-points.size()];
        };
        auto mass=[&](uint32_t row) {
          auto &p=marker(row);
          return double(density*h*h*h/8)*(p[3]>0 ? p[3] : p[1]);
        };
        scale=contactFractions(bodies,load,hits.data(),uint32_t(hits.size()),mass);
        // Transport already followed the admissible geometric path.
        // Undo the unaccepted part of the physical velocity projection.
        for(auto &hit:hits) if(hit.kind()==ContactShare::refund) {
          auto &p=marker(hit.marker);
          if(p[3]>0) for(int a=0;a<3;++a)
            p[4+a]+=float((1-scale[hit.receiver])*hit.impulse[a]/mass(hit.marker));
        }
      }
      // Scale the complete interval once, including inlet batches.
      // Failed sweeps never commit a partial impulse to the rigid clock.
      for(size_t j=0;j<pending.size();++j) {
        auto factor=scale[mobileRows[j%mobileRows.size()]];
        for(int a=0;a<6;++a) {
          frame->hits[j].total[a]+=factor*pending[j].total[a];
          frame->hits[j].late[a]+=factor*pending[j].late[a];
        }
      }
      Wrenches kick(bodies.size());
      for(size_t i=0;i<load.size();++i) {
        for(auto &v:load[i]) v*=scale[i];
        if(scale[i]==1) {
          loads[i]=end[i];
          continue;
        }
        for(int a=0;a<6;++a) addContactLoad(loads[i],a,load[i][a]);
        loads[i].wallWork+=std::llround(scale[i]*(double(end[i].wallWork)-loads[i].wallWork));
      }
      walls.refund(loads.data(),scale);
      if(!hits.empty() && (s+1)%(steps/rigidSteps)!=0) {
        Response(bodies).apply(load,kick);
        impact.resize(kick.size());
        for(size_t i=0;i<kick.size();++i)
          for(int a=0;a<6;++a) impact[i][a]=float(kick[i][a]);
      }
    }
  };
  auto bulk=[&](int s,std::vector<Marker> &packets) {
    auto id=[&](uint32_t row) {
      return ids.at(tick,row<slots.size() ? slots[row] : issued+(row-uint32_t(slots.size())));
    };
    auto order=[](Key a,Key b) {
      return std::lexicographical_compare(a.rbegin(),a.rend(),b.rbegin(),b.rend());
    };
    // Only current transfer support is needed. The next substep rebuilds
    // the grid at the actual transported positions, including new children.
    std::set<Key,decltype(order)> support(order);
    struct Bounds { Key lo,hi; };
    std::map<Key,Bounds,decltype(order)> tiles(order);
    // Only the support set needs sorted iteration. Cache the tile
    // bounds for local particle runs, checking the full key on alias.
    std::array<std::pair<const Key,Bounds>*,4096> cache{};
    for(auto &p:points) {
      Key key{},cell{};
      for(int a=0;a<3;++a) {
        cell[a]=int(std::floor(p[a]/h));
        key[a]=tile_origin(cell[a]);
      }
      uint32_t hash=uint32_t(key[0])+31u*uint32_t(key[1])+961u*uint32_t(key[2]);
      auto &entry=cache[(hash>>3)%cache.size()];
      if(!entry || entry->first!=key)
        entry=&*tiles.try_emplace(key,Bounds{cell,cell}).first;
      auto &box=entry->second;
      for(int a=0;a<3;++a) {
        box.lo[a]=std::min(box.lo[a],cell[a]);
        box.hi[a]=std::max(box.hi[a],cell[a]);
      }
      if(tiles.size()>tileLimit) throw capacityError("Liquid tile limit exceeded");
    }
    // A centre hat touches floor(p/h) and its positive neighbour.
    // Either can wet a buried centre one cell farther out, whose
    // divergence needs the next face. Include both ends [-2,+3].
    for (auto &[key,box]:tiles)
      for (int z=tile_origin(box.lo[2]-2);z<=box.hi[2]+3;z+=8)
        for (int y=tile_origin(box.lo[1]-2);y<=box.hi[1]+3;y+=8)
          for (int x=tile_origin(box.lo[0]-2);x<=box.hi[0]+3;x+=8) {
            support.insert({x,y,z});
            if(support.size()>tileLimit) throw capacityError("Liquid tile limit exceeded");
          }
    uint32_t n=uint32_t(support.size()), cells=512*n, count=uint32_t(points.size());
    // Release resized walls before recycling so their storage can
    // fund the new grid in the same interval.
    if(fixed && covered.size()!=n) wallPages={};
    recycle();
    caps.cover(n);
    if(count>caps.markers) throw capacityError("Liquid marker and tile storage exceeds available scratch memory");
    // Consecutive domains share scratch. Charge rows, Krylov vectors,
    // staging and the three possible readback records per moving cell.
    uint64_t pressureBytes=Capacity::hostBytes(cells,count,flows.rate!=0)-(mobile ? 0 : 64ull*cells);
    if(pressureBytes>hostAvailable)
      throw capacityError("Not enough host memory for liquid pressure");
    caps.trim(points);
    caps.trim(gas);
    caps.trim(slots);
    caps.trim(contact);
    caps.trim(clearance);
    if(affine) caps.trim(*affine);
    Grid grid({"liquid",h,{},n});
    grid.resize(n);
    std::copy(support.begin(),support.end(),static_cast<Key*>(grid.keys.data(0)));
    grid.rebuild();
    uint32_t samples=std::max(count,cells);
    auto reserved=markerCapacity(count);
    auto column=[&](uint32_t stride,size_t minimum=0) {
      return View{{alloc(std::max(minimum,markerCapacity(samples)*stride)).view()},samples,stride,samples};
    };
    auto positions=column(12);
    // The marker manifold overwrites the retired grid normals. Saving
    // twelve bytes per marker covers the four-byte query order.
    world::Contacts contacts{column(4),column(12,28*reserved),column(12),column(8)};
    auto markers=upload(points.data(),count*sizeof(Marker),nullptr,reserved*sizeof(Marker));
    Pages pages{{},upload(grid.keys.data(0),12*n),upload(grid.lookup.data(0),8*grid.lookup.count()),
                positions.pages[0],markers};
    for (int i=0;i<7;i++) pages.push_back(alloc(cells*(i==0?44:i<4?16:4)).view());
    for (auto v:{contacts.distance,contacts.normal,contacts.velocity}) pages.push_back(v.pages[0]);
    uint32_t zero[5]={};
    pages.push_back(upload(zero,sizeof zero));
    DeviceGrid lattice{};
    lattice.h=h;
    lattice.directory.keys={{pages[1]},n,12,n};
    auto entries=grid.lookup.count();
    lattice.directory.lookup={{pages[2]},entries,8,entries};
    uint32_t dims[]={n,entries-1};
    lattice.directory.size=upload(dims,sizeof(dims));
    // Only the ordered tile keys and prepared pose determine wall
    // sampling. Pressure, shear, marker visibility and loads stay live.
    bool reuse=fixed && covered.size()==n && std::equal(covered.begin(),covered.end(),support.begin());
    auto wallPage=[&](size_t i,size_t bytes) {
      if(!fixed) return alloc(bytes).view();
      if(!wallPages[i]) wallPages[i]=device.allocate({bytes,Memory::device});
      return wallPages[i]->view();
    };
    auto faces=[&](uint32_t components=1,int index=-1) {
      uint32_t stride=face_slots*4*components;
      return View{{index<0 ? alloc(n*stride).view():wallPage(index,n*stride)},n,stride,n};
    };
    world::Walls boundary{faces(1,0),faces(viscosity>0 ? 3:1,1),0,reuse};
    pages.push_back(boundary.solid_frac.pages[0]);
    pages.push_back(boundary.solid_vel.pages[0]);
    auto &fields=lattice.fields;
    fields["fraction"]=boundary.solid_frac;
    fields["pressure"]={{pages[10]},n,2048,n};
    fields["wall_distance"]=contacts.distance;
    fields["expansion"]={{pages[9]},n,2048,n};
    for(auto key:{"aperture","mac","wall","volume"}) {
      fields[key]=faces();
      pages.push_back(fields[key].pages.front());
    }
    // No new secondary can survive its first interval in this case.
    if (water.lifeMax<=dt) water.types=0;
    auto rim=[&](uint32_t i) {
      return Rim{id(i) ^ (tick*0xd1342543de82ef95ull) ^ (uint64_t(s)*0x9e3779b97f4a7c15ull)};
    };
    uint32_t orderOffset=uint32_t((water.types ? 10:3)*reserved);
    auto drift=alloc(4*(orderOffset+reserved)).view();
    auto queryOrder=drift;
    queryOrder.offset+=4ull*orderOffset;
    queryOrder.bytes=4*reserved;
    pages.push_back(drift);
    pages.push_back(external.count ? upload(external.records.data(),external.records.size()) : pages[1]);
    pages.push_back(external.count ? upload(external.payload.data(),external.payload.size()) : pages[1]);
    pages.push_back(affine ? upload(affine->data(),count*sizeof(Affine),nullptr,reserved*sizeof(Affine)) : alloc(4).view());
    pages.push_back(alloc(4*reserved).view());
    pages.push_back(alloc(44*cells).view());
    pages.push_back(flowBoxes());
    pages.push_back(alloc(std::max(4u,seeds*8)).view());
    Page area{};
    if (water.types) {
      area=drift;
      area.offset+=12*count;
      area.bytes=28*count;
      // The transport pass consumes the neck draw and overwrites
      // that same word with the funded number of ligaments.
      auto &clear=alloc(28*reserved,Memory::upload);
      auto *data=static_cast<float*>(clear.mapped());
      std::memset(data,0,area.bytes);
      for (uint32_t i=0;i<count;++i) {
        data[7*i+5]=rim(i).neck();
        if(points[i][3]<0) data[7*i+6]=gas[i]/-points[i][3];
      }
      // An unfinished layer is connected to the nozzle. Its partial
      // weight must not be mistaken for a free tip before the refill.
      if(refining) for(auto last:cursor->parcels) {
        auto i=Cursor::parcelRow(slots,last);
        if(i<count) data[7*i+5]=0;
      }
      chunks.push_back({"liquid.clear",count,{Copy{prefix(clear,area.bytes),area},Barrier{}}});
    }
    Buffer *contactLoad=nullptr;
    View impulses{};
    if(!loads.empty())
      impulses={{upload(loads.data(),loads.size()*sizeof(Load))},loads.size(),sizeof(Load),uint32_t(loads.size())};
    std::array<Page,29> configs{};
    {
      const float relaxation=.5f*std::sqrt((std::hypot(gravity[0],gravity[1],gravity[2])+.072f/(density*h*h))/h);
      auto pass=[&](uint32_t op) {
        uint32_t items=op==1 || op==6 || op==22 ? count:cells;
        if (op==14) items=seeds;
        if (op==15 || op==26 || op==28) items=count;
        if (op==25 || op==27) items=n+uint32_t(op==25);
        if (!items) return;
        Config c{op,items,grid.lookup.count()-1,cells,h,dt,
                 viscosity*dt/(h*h),density,gravity[0],gravity[1],gravity[2],duration,dt,external.count,uint32_t(affine!=nullptr),water,
                 flows.sources,uint32_t(flows.boxes.size()),0,inverseCapillary,uint32_t(loads.size()),relaxation};
        if(op==6 && ports.empty()) c.sources=0;
        if (!configs[op].bytes) configs[op]=parameters(c);
        pages[0]=configs[op];
        Dispatch d{"liquid_step",liquidGroups(items),pages};
        chunks.push_back({"liquid."+std::to_string(op),items,{std::move(d),Barrier{}}});
      };
      // Use the transfer counters before deposition. During scatter
      // the fractional channel binds the order page in the drift tail.
      pass(25);
      pass(26);
      pass(27);
      pages[22]=pages[27];
      pages[27]=queryOrder;
      pass(28);
      pages[27]=pages[22];
      pages[22]=drift;
      // The pressure page is free through the incident pass. Use its
      // integer view to accumulate the masked part of each centre hat.
      auto portsPage=pages[29];
      pages[29]=pages[10];
      pass(0);
      correct(0,initial);
      service.stencils(step,float(s)/steps,h,markers,count,pages[26],queryOrder);
      float fraction=float(s+1)/steps;
      auto free=response(loads.data(),fraction);
      uint32_t momentCapacity=0;
      Transfer correction;
      if(!loads.empty()) {
        // One index per face. Cache at most one candidate face per
        // voxel, within the arena admitted for this tank.
        auto bytes=std::min<uint64_t>(caps.patches,8ull*(1ull+n*face_slots+uint64_t(world::patch_words)*cells));
        auto arena=wallPage(2,bytes);
        fields["patches"]={{arena},bytes/8,8,uint32_t(bytes/8)};
        if(mobile) {
          struct Header { uint32_t moving; Vec3 center; };
          std::vector<uint32_t> info(2+4*bodies.size());
          for(size_t i=0;i<bodies.size();++i) {
            Header row{uint32_t(bodies[i].inverseMass>0),loads[i].center};
            std::memcpy(info.data()+2+4*i,&row,sizeof row);
          }
          fields["patch_count"]={{upload(info.data(),4*info.size())},info.size(),4,uint32_t(info.size())};
          momentCapacity=3*cells;
          auto moments=alloc(momentCapacity*sizeof(FaceMoment)).view();
          fields["moments"]={{moments},momentCapacity,sizeof(FaceMoment),momentCapacity};
        } else fields["patch_count"]={{upload(zero,4)},1,4,1};
      }
      auto walls=[&](const Vector &velocity) {
        correct(1,velocity,0,&correction);
        service.faces(step,fraction,lattice,boundary);
        ++boundary.substep;
      };
      walls(free);
      pass(8);
      // A linear marker stencil overlaps the exclusion layer out to 1.22 h.
      contacts.reach=1.22f*h;
      service.points(step,float(s+1)/steps,positions,cells,contacts);
      // Use the same end-pose apertures for vacancy and pressure.
      pass(1);
      if(viscosity>0 && !loads.empty()) fields["shear"]=faces(4);
      auto incident=[&] {
        pass(2);
        if (viscosity>0) {
          // Each implicit solve spans the transport step. The six-link
          // Jacobi radius bounds the red-black relaxation factor. Reduce
          // the asymptotic mode to single-precision accuracy.
          double a=6.*viscosity*dt/(h*h);
          double r=a/(1+a);
          double factor=2/(1+std::sqrt(1-r*r))-1;
          int sweeps=std::max(1,int(std::ceil(std::log(1.e-7)/std::log(std::max(factor,1.e-15)))));
          for (int k=0;k<sweeps;++k) { pass(17); pass(18); }
          if (!loads.empty()) {
            pages[3]=fields.at("shear").pages.front();
            pass(20);
            pages[3]=positions.pages.front();
          }
        }
        pass(3); pass(16);
      };
      incident();
      pages[29]=portsPage;
      pass(4);
      pass(19);
      auto read=[&](Page page) -> Buffer& {
        auto &out=alloc(page.bytes,Memory::readback);
        chunks.push_back({"liquid.read",1,{Copy{page,out.view()},Barrier{}}});
        return out;
      };
      auto &packed=read(pages[8]);
      auto wet=pages[20];
      wet.bytes=(flows.rate ? 12:8)*cells;
      auto &active=read(wet);
      wet.bytes=4*cells;
      Buffer *momentCount=nullptr,*momentData=nullptr;
      if(mobile) {
        auto totals=fields.at("patch_count").pages.front();
        totals.bytes=8;
        momentCount=&read(totals);
        momentData=&read(fields.at("moments").pages.front());
      }
      // Diffusion used the free wall velocity. Return exactly its
      // reaction before the pressure solve. Pass 19 cleared pressure.
      Buffer *shear=nullptr;
      if(fields.count("shear")) {
        service.integrate(step,fraction,lattice,dt,impulses,nullptr);
        shear=&read(impulses.pages[0]);
        fields.erase("shear");
      }
      flush();
      if(fixed && !reuse) covered.assign(support.begin(),support.end());
      uint32_t number=mobile ? static_cast<const uint32_t*>(momentCount->mapped())[1]:0;
      if(number>momentCapacity) throw capacityError("Liquid moving face capacity exceeded");
      // A record can touch two wet rows. Include spare vector capacity
      // and the second copy for sealed components during the solve.
      if(pressureBytes+384ull*number>hostAvailable)
        throw capacityError("Not enough host memory for moving wall moments");
      wallRoom-=std::min<uint64_t>(wallRoom,pressureBytes+384ull*number);
      ProjectionRows rows(grid,packed.mapped(),active.mapped());
      auto system=rows.assemble(bodies,double(density)*h*h*h,
                      mobile ? static_cast<const FaceMoment*>(momentData->mapped()):nullptr,number);
      if(shear && mobile) {
        auto kicked=response(static_cast<const Load*>(shear->mapped()),fraction);
        Wrenches change(bodies.size());
        for(size_t i=0;i<bodies.size();++i) for(int a=0;a<6;++a)
          change[i][a]=double(kicked[i][a])-free[i][a];
        system.incident(change);
        free=std::move(kicked);
      }
      system.limitMotion(free);
      Joint::Fill fill{Joint::Field(rows.count),h*relaxation,h/dt,std::vector<float>(rows.count)};
      for(uint32_t i=0;i<cells;++i) if(rows.index[i]!=absent) {
        fill.volume[rows.index[i]]=rows.wet[i]-2.f;
        fill.outlet[rows.index[i]]=rows.wet[cells+i];
      }
      flows.supply(ports,dt,h,&rows);
      fill.ports=&ports;
      Joint::Result solved;
      try {
        solved=system.solve(std::min(1.e-6,5.e-5*h/dt),device,rows.coordinates(),&fill);
      } catch(const core::Error &) {
        throw;
      } catch(const std::runtime_error &e) {
        throw Error("liquid.projection",e.what(),"Reduce the frame interval.");
      }
      ++balance.projections;
      balance.iterations+=solved.iterations;
      auto write=[&](Page target,const Joint::Field &input,double scale) {
        auto &b=alloc(target.bytes,Memory::upload);
        auto v=static_cast<float*>(b.mapped());
        for(uint32_t i=0;i<cells;++i) {
          auto j=rows.index[i];
          v[i]=j==absent ? 0:float(scale*input[j]);
        }
        chunks.push_back({"liquid.write",1,{Copy{b.view(),target},Barrier{}}});
      };
      if(!ports.empty()) {
        // Reuse the reservoir counters before the transport fence.
        auto &b=alloc(8*seeds,Memory::upload);
        auto v=static_cast<float*>(b.mapped());
        for(uint32_t i=0;i<seeds;++i) {
          v[2*i]=ports[i].sealed ? 0:ports[i].speed;
          v[2*i+1]=float(ports[i].normalCell);
        }
        chunks.push_back({"liquid.port",seeds,{Copy{b.view(),pages[29]},Barrier{}}});
      }
      write(pages[10],solved.q,double(density)*h/dt);
      write(wet,solved.discarded,1);
      write(pages[9],fill.volume,1./h);
      Vector accepted=free;
      if(mobile) {
        for(size_t i=0;i<bodies.size();++i) for(int a=0;a<6;++a)
          accepted[i][a]+=float(solved.velocity[i][a]);
        walls(accepted);
        // The geometry is frozen. Only the wall speed and its slip
        // extension change before the final gather.
        pass(8);
        service.points(step,fraction,positions,cells,contacts);
      }
      pass(7);
      pass(13);
      auto residual=pages[15];
      residual.offset+=4;
      residual.bytes=sizeof(Projection);
      auto &defect=read(residual);
      Buffer *integral=nullptr;
      if(!loads.empty()) {
        service.integrate(step,fraction,lattice,dt,impulses,nullptr);
        integral=&read(impulses.pages[0]);
      }
      flush();
      Projection error;
      std::memcpy(&error,defect.mapped(),sizeof error);
      if(!(error.residual*dt<=.001f && std::isfinite(error.discarded)))
        throw Error("liquid.projection","Pressure projection failed, cell volume error "+
                    std::to_string(error.residual*dt),"Reduce the frame interval.");
      balance.error=std::max(balance.error,double(error.residual*dt));
      if(integral) {
        auto end=static_cast<const Load*>(integral->mapped());
        // Independent quadrature of the final pressure must reproduce
        // the wall twist used in the flux, including every welded arm.
        auto measured=response(end,fraction);
        for(size_t i=0;i<measured.size();++i) {
          if(!solved.limitVelocity.empty()) for(int a=0;a<6;++a)
            measured[i][a]+=float(solved.limitVelocity[i][a]);
          auto difference=[&](int a) {
            return std::hypot(measured[i][a]-accepted[i][a],measured[i][a+1]-accepted[i][a+1],
                              measured[i][a+2]-accepted[i][a+2]);
          };
          double slip=duration/h*(difference(0)+bodies[i].radius*difference(3));
          if(!(slip<=.001)) throw Error("liquid.coupling","Inconsistent pressure reaction, wall slip "+
                                       std::to_string(slip),"Reduce the frame interval.");
          balance.slip=std::max(balance.slip,slip);
        }
        final=std::move(accepted);
        if(intervals) {
          auto &out=(*intervals)[s];
          out.reserve(loads.size());
          for(size_t i=0;i<loads.size();++i) {
            smoke::WaterLoad r{other[i].id};
            for(int a=0;a<3;++a) {
              r.impulse[a]=float(end[i].liquidImpulse(a,loads[i]));
              r.moment[a]=float(end[i].liquidImpulse(a+3,loads[i]));
            }
            out.push_back(r);
          }
        }
        std::memcpy(loads.data(),end,loads.size()*sizeof(Load));
      }
      if(!affine || !loads.empty() || (water.types&6)!=0) pass(21);
      if(!loads.empty()) { pass(23); pass(24); }
      if(!affine) pass(22);
      pass(6);
      // A pressure-driven jet can start from rest. Measure actual transport
      // after projection, including the ballistic and buoyant phases.
      auto &maximum=alloc(4,Memory::readback);
      auto speedPage=pages[15];
      speedPage.offset+=12;
      speedPage.bytes=4;
      chunks.push_back({"liquid.travel",1,{Copy{speedPage,maximum.view()},Barrier{}}});
      flush();
      float maximumSpeed;
      std::memcpy(&maximumSpeed,maximum.mapped(),4);
      contactLoad=integral;
      sweep(s,1,count,maximumSpeed,pages,integral ? impulses.pages[0]:Page{},contactLoad,orderOffset);
      if (flows.reservoir) {
        pass(14);
        pass(15);
      }
    }
    Buffer *fill=nullptr;
    if (flows.reservoir) {
      fill=&alloc(seeds*8,Memory::readback);
      auto budgetPage=pages[29];
      budgetPage.bytes=seeds*8;
      chunks.push_back({"liquid.fill",seeds,{Copy{budgetPage,fill->view()},Barrier{}}});
    }
    Buffer *derivatives=nullptr;
    if (affine) {
      derivatives=&alloc(reserved*sizeof(Affine),Memory::readback);
      chunks.push_back({"liquid.affine",count,{Copy{pages[25],prefix(*derivatives,pages[25].bytes)},Barrier{}}});
    }
    auto &failed=alloc(sizeof zero,Memory::readback);
    chunks.push_back({"liquid.check",1,{Copy{pages[15],failed.view()},Barrier{}}});
    auto &out=alloc(reserved*sizeof(Marker),Memory::readback);
    chunks.push_back({"liquid.output",count,{Copy{markers,prefix(out,markers.bytes)},Barrier{}}});
    Buffer *births=nullptr;
    if (water.types) {
      births=&alloc(28*reserved,Memory::readback);
      chunks.push_back({"liquid.air",count,{Copy{area,prefix(*births,area.bytes)},Barrier{}}});
    }
    flush();
    auto failure=*static_cast<uint32_t*>(failed.mapped());
    if (failure&1)
      throw Error("liquid.transfer","Liquid transfer overflow",
                  "Reduce source speeds and check for overlapping liquid sources.");
    if (failure&2)
      throw Error("liquid.support","Liquid left the active grid during transfer",
                  "Reduce the frame interval and check for sources overlapping solids.");
    if (failure&4)
      throw Error("liquid.transfer","Liquid marker below transfer resolution",
                  "Increase source volume or reduce the voxel size.");
    if (report) {
      auto diagnostics=static_cast<uint32_t*>(failed.mapped());
      Projection current{};
      std::memcpy(&current.residual,diagnostics+1,4);
      std::memcpy(&current.discarded,diagnostics+2,4);
      report->residual=std::max(report->residual,current.residual);
      report->discarded=std::max(report->discarded,current.discarded);
    }

    std::memcpy(points.data(),out.mapped(),markers.bytes);
    auto emission=births ? static_cast<const float*>(births->mapped()) : nullptr;
    auto gradient=derivatives ? static_cast<const Affine*>(derivatives->mapped()) : nullptr;
    std::vector<float> saved;
    std::vector<Affine> gradients;
    std::vector<uint32_t> occupancy;
    if(fill) {
      auto data=static_cast<const uint32_t*>(fill->mapped());
      occupancy.assign(data,data+2*seeds);
    }
    // The first inlet batch reuses the arena. Preserve pending donor
    // data only if a batch actually exists. Resolve spray births after
    // contact so a daughter cannot inherit the unscaled velocity.
    bool copied=false;
    resolve(s,packets,occupancy.empty() ? nullptr:occupancy.data(),contactLoad,[&] {
      if(copied) return;
      copied=true;
      if(emission) { saved.assign(emission,emission+7*count); emission=saved.data(); }
      if(gradient) { gradients.assign(gradient,gradient+count); gradient=gradients.data(); }
    });
    // Resolve births in donor order after the last contact sweep.
    // Reserve before taking references to donors or debiting water.
    float cutoff=h*h*1.e-4f;
    // Transport one patch of entrained air inside the contact skin.
    // Playback resolves the patch into equal-area bubble samples.
    float parcel=3.14159265f*.18f*.18f*h*h;
    auto airCount=[&](float patch,uint32_t row) {
      if (!(water.types&(patch<0 ? 4:2))) return 0;
      float area=std::abs(patch);
      if (area==0) return 0;
      // A sub-parcel patch contributes its expected optical area without
      // requiring a separate tiny particle at every converging marker.
      if (area<parcel) {
        auto rng=rim(row);
        rng.key^=0x243f6a8885a308d3ull;
        return int(rng.sample()*parcel<area);
      }
      return std::clamp(int(std::min(16.f,area/parcel+.5f)),1,16);
    };
    // Transport already applied a common .65 s half-life before the
    // contact sweep. Adjust that step once, in the phase it reached.
    // The sign of the returned age tracks submergence through restarts.
    const float film=std::exp2(dt*(1/.65f-1/.32f));
    const float submerged=std::exp2(dt*(1/.65f-1/2.39f));
    auto survives=[&](Marker &p,uint32_t row) {
      if (p[3]==0) { balance.removed(p); return false; }
      if (p[7]==0) return true;
      // Independent of compaction, time step and checkpoint boundaries.
      float life=water.lifeMin+(water.lifeMax-water.lifeMin)*Rim{id(row)}.sample();
      if (p[3]<0) {
        if(row<count) p[3]*=p[7]<0 ? submerged:film;
        return -p[3]>=cutoff && std::abs(p[7])<life && (water.types&(p[7]<0 ? 4:2));
      }
      // Positive water mass with negative age is a detached fragment.
      // Expiry ends emission membership, not flight. Wet contact in
      // transport or sufficient settled volume can start a pool.
      if (p[7]>=life) p[7]=-p[7];
      return true;
    };
    // Contact signs share the existing strand readback, including
    // zero-strand donors. Map them to rows after stable compaction.
    auto strandCount=[](float n) { return uint32_t(n<0 ? -1-n:n); };
    size_t birthsCount=0;
    std::vector<uint32_t> rows;
    rows.reserve(count);
    for (uint32_t i=0;i<count;i++) {
      if (!survives(points[i],i)) continue;
      if (emission) {
        auto e=emission+7*i;
        birthsCount+=airCount(e[0],i);
        if (water.types&1) {
          auto walls=e[4]<0 ? uint8_t(-e[4]) : 0;
          contact.push_back(walls | (e[5]<0 && points[i][3]>0 ? 64 : 0));
          float pad=8*std::numeric_limits<float>::epsilon()*(h+std::max({
            std::abs(points[i][0]),std::abs(points[i][1]),std::abs(points[i][2])}));
          // A donor can recoil after the sweep. Its old clearance
          // no longer bounds links at the displaced position.
          clearance.push_back(e[0]==0 && e[4]<=0 ? std::max(0.f,e[6]-pad):0.f);
        }
        if (e[4]>0) birthsCount+=2*strandCount(e[5]);
      }
      rows.push_back(i);
    }
    // Reserve for candidates but charge capacity only for survivors.
    // Short-lived air may already have vented at its first publication.
    size_t donors=rows.size(), capacity=std::min<size_t>(caps.markers,donors+birthsCount);
    rows.reserve(capacity);
    points.reserve(capacity);
    gas.resize(donors);
    gas.reserve(capacity);
    for (size_t j=0;j<donors;++j) {
      points[j]=points[rows[j]];
      gas[j]=points[j][3]<0 ? -points[j][3]*emission[7*rows[j]+6]:0.f;
    }
    points.resize(donors);
    uint32_t next=count;
    auto append=[&](Marker &child,float volume=0) {
      // Keep the original birth ordinal even if the previous child expired.
      if (next==UINT32_MAX || next-count>=UINT32_MAX-issued) throw capacityError("Liquid birth ID range exceeded");
      uint32_t row=next++;
      if (!survives(child,row)) return;
      if (points.size()>=caps.markers) throw capacityError("Liquid particle capacity exceeded");
      rows.push_back(row);
      points.push_back(child);
      gas.push_back(volume);
    };
    for (size_t j=0;birthsCount && j<donors;++j) {
      uint32_t i=rows[j];
      auto &donor=points[j];
      auto e=emission+7*i;
      if (int air=airCount(e[0],i)) {
        // Sample the entrained patch independently of the outgoing rim.
        // Its area is bounded by local inward flux and dissipation.
        auto rng=rim(i);
        rng.key^=0x94d049bb133111ebull;
        float remaining=std::max(parcel,std::abs(e[0]));
        float jitter=flows.birthRadius(donor,.12f*h);
        for (int k=air;k>0;--k) {
          auto bubble=donor;
          float share=k==1 ? remaining : remaining/k*(.5f+rng.sample());
          remaining-=share;
          bubble[3]=-share;
          bubble[7]=std::copysign(dt,e[0]);
          // Scatter within the contact skin, independently of patch size.
          for (int a=0;a<3;++a) bubble[a]+=jitter*(2*rng.sample()-1);
          append(bubble,share*e[6]);
        }
      }
      if (e[4]>0) {
        // Body and thin end drift separately. Both carry real water
        // through the same drag, contact and re-entry passes.
        auto rng=rim(i);
        float strength=std::sqrt(e[4]);
        Marker base=donor, drop=base;
        uint32_t strands=strandCount(e[5]);
        float released=(base[3]/64)*strength*rng.neck();
        float strand=released/strands;
        if(strands>UINT32_MAX-next || next-count>UINT32_MAX-issued ||
           strands>UINT32_MAX-issued-(next-count)) throw capacityError("Liquid birth ID range exceeded");
        if (strand<transferMass) { next+=strands; continue; }
        drop[7]=dt;
        float speed=std::hypot(e[1],e[2],e[3]);
        Vec3 axis{};
        for (int a=0;a<3;++a) axis[a]=e[1+a]/speed;
        // Resolve only the sub-grid part of the tip travel and stay
        // inside the donor's .22h contact skin. Recoil preserves both
        // first moment and momentum. Each kick stays below its KE cap.
        float skin=flows.birthRadius(base,.22f*h);
        if (skin==0) { next+=strands; continue; }
        donor[3]-=released;
        float length=std::min((.18f/.22f)*skin,speed*dt)*strength;
        // Each ligament starts on a finite patch, not at the marker
        // centre. Sample uniformly in its tangent disk. Leave room for
        // the full tip length within the contact clearance sphere.
        float radius=std::min(.25f*h*std::cbrt(base[3]),std::sqrt(skin*skin-length*length));
        int a0=std::abs(axis[0])<.75f ? 0:1, a1=(a0+1)%3, a2=(a0+2)%3;
        float inv=1/std::hypot(axis[a1],axis[a2]);
        Vec3 tangent{}, root{};
        tangent[a1]=axis[a2]*inv;
        tangent[a2]=-axis[a1]*inv;
        // Independent radial launches all start from the original
        // donor. Sum their recoil on the remaining water. Since each
        // velocity offset is proportional to its displacement, the
        // summed offset also preserves angular momentum.
        // Share the remaining work over the whole fan. A common dv/dx
        // keeps the donor recoil radial even for unequal strand masses.
        std::array<float,16> tails{};
        float speed2=0;
        for (uint32_t k=0;k<strands;++k) {
          auto split=pinch(strand,speed,h,density,inverseCapillary,rng.sample(),transferMass);
          tails[k]=split.satellite;
          speed2+=split.speed*split.speed;
        }
        speed=std::sqrt(speed2/strands);
        auto launch=[&](float weight) {
          drop[3]=weight;
          float r=radius*std::sqrt(rng.sample()), angle=6.28318530718f*rng.sample();
          float x=r*std::cos(angle), y=r*std::sin(angle);
          for (int a=0;a<3;++a) {
            int b=(a+1)%3, c=(a+2)%3;
            root[a]=x*tangent[a]+y*(axis[b]*tangent[c]-axis[c]*tangent[b]);
            float dx=root[a]+axis[a]*length, dv=(dx/skin)*speed;
            drop[a]=base[a]+dx;
            donor[a]-=dx*(drop[3]/donor[3]);
            drop[4+a]=base[4+a]+dv;
            donor[4+a]-=dv*(drop[3]/donor[3]);
          }
          append(drop);
        };
        for (uint32_t k=0;k<strands;++k) {
          launch(strand-tails[k]);
          if(tails[k]>0) launch(tails[k]);
        }
      }
    }
    for (auto &p : points) {
      for (float x : p) if (!std::isfinite(x)) throw stateError("Nonfinite marker");
      if (p[3]==0) throw Error("liquid.support","Marker lost grid support",
          "Reduce the frame interval and check for sources overlapping solids.");
    }
    if (affine) {
      affine->resize(rows.size());
      auto data=gradient;
      for(size_t i=0;i<rows.size();++i)
        (*affine)[i]=rows[i]<count && points[i][7]==0 ? data[rows[i]] : Affine{};
    }
    if(next-count>UINT32_MAX-issued) throw capacityError("Liquid birth ID range exceeded");
    for(auto &r:rows) r=r<count ? slots[r] : issued+(r-count);
    issued+=next-count;
    slots.swap(rows);
  };
  auto interval=[&](int s) {
    walls.pairs.clear();
    wallRoom=caps.wallBudget;
    contact.clear();
    clearance.clear();
    columns.clear();
    std::vector<Marker> packets;
    if(!points.empty()) bulk(s,packets);
    else {
      flows.supply(ports,dt,h,nullptr);
      resolve(s,packets,nullptr,nullptr,[]{});
    }
    const size_t inletBegin=points.size();
    auto deliver=[&](Marker marker) {
      if (!marker[3]) return;
      if (points.size()>=caps.markers) throw capacityError("Liquid particle capacity exceeded");
      if (issued==UINT32_MAX) throw capacityError("Liquid birth ID range exceeded");
      slots.push_back(issued++);
      points.push_back(marker);
      gas.push_back(0);
    };
    // The earlier crossing (three quarters of flight) follows the
    // later one in the sweep batches. Fill each layer downstream first.
    for(size_t n=0;n<packets.size();++n) {
      size_t j=refining ? packets.size()-1-n:n;
      auto &packet=packets[j];
      if(refining && columns[j].index!=UINT32_MAX && packet[3]>0) {
        auto column=columns[j].index;
        auto &last=cursor->parcels[column];
        // One pitch holds two quadrature samples under gravity.
        float capacity=flows.seeds[column][3]*(gravity==Vec3{} ? 1.f:.5f);
        auto i=Cursor::parcelRow(slots,last);
        if(i<points.size()) {
          float before=points[i][3];
          if(flows.refill(points[i],packet,capacity,h,columns[j].distance)) {
            if(affine && i<affine->size())
              for(auto &row:(*affine)[i]) for(auto &x:row) x*=before/points[i][3];
            if(i<contact.size()) {
              contact[i]|=64; // connected bulk, just like a new inlet marker
              clearance[i]=0;
            }
            if(points[i][3]>=capacity) last=UINT32_MAX;
          }
        }
        if(packet[3]>0) last=packet[3]<capacity ? issued:UINT32_MAX;
      }
      deliver(packet);
    }
    // A discharge supports the upstream column at this very substep.
    // Never treat a rejoined spray child as an inlet by its slot ID.
    if (dt>0 && (water.types&1)) {
      std::vector<uint32_t> stretching;
      // Landed volume belongs to a visible pressure centre. Query
      // just the spray at its accepted endpoint, after the final
      // possible inlet sweep. Reuse the transfer stencil service and
      // the retired solve arena, in bounded batches.
      std::vector<uint8_t> hidden;
      if(canLand(points,contact)) {
        hidden.resize(contact.size());
        constexpr size_t batch=65536;
        std::vector<Marker> spray;
        std::vector<size_t> index;
        auto visibility=[&] {
          if(spray.empty()) return;
          recycle();
          correct(1,final);
          auto waterPage=upload(spray.data(),spray.size()*sizeof(Marker));
          auto blocked=alloc(spray.size()*4).view();
          service.stencils(step,float(s+1)/steps,h,waterPage,uint32_t(spray.size()),blocked);
          auto &out=alloc(blocked.bytes,Memory::readback);
          chunks.push_back({"liquid.landing",1,{Copy{blocked,out.view()},Barrier{}}});
          flush();
          auto masks=static_cast<const uint32_t*>(out.mapped());
          for(size_t i=0;i<spray.size();++i) hidden[index[i]]=uint8_t(masks[i]>>24);
          spray.clear();
          index.clear();
        };
        for(size_t j=0;j<contact.size();++j) if(points[j][3]>0 && points[j][7]!=0) {
          spray.push_back(points[j]);
          index.push_back(j);
          if(spray.size()==batch) visibility();
        }
        visibility();
      }
      // New inlet packets and breakup children did not pass through
      // the bulk clearance query. Do not infer free space around them.
      clearance.resize(points.size(),0);
      auto blockedLinks=[&](const std::vector<std::array<int,2>> &pairs) {
        recycle();
        correct(1,final);
        std::vector<Vec3> ends;
        ends.reserve(2*pairs.size());
        for(auto pair:pairs) for(int i:pair) {
          auto &p=points[i];
          ends.push_back({p[0],p[1],p[2]});
        }
        auto input=upload(ends.data(),ends.size()*sizeof(Vec3));
        auto mask=alloc(4*pairs.size()).view();
        service.segments(step,float(s+1)/steps,input,uint32_t(pairs.size()),mask);
        auto &out=alloc(mask.bytes,Memory::readback);
        chunks.push_back({"liquid.links",uint32_t(pairs.size()),{Copy{mask,out.view()},Barrier{}}});
        flush();
        return static_cast<const uint32_t*>(out.mapped());
      };
      separate_fragments(points,h,dt,inletBegin,density,reference,contact,&stretching,hidden,
                         clearance,blockedLinks,threads);
      // One quadrature sample of the sub-cell neck and pinch time at
      // each actual donor along the rim. In the absence of a resolved
      // strand axis take an isotropic orientation in the donor frame.
      for(uint32_t j:stretching) {
        auto &p=points[j];
        Rim rng{ids.at(tick,slots[j]) ^ (tick*0xd1342543de82ef95ull) ^ (uint64_t(s)*0x9e3779b97f4a7c15ull)};
        auto pair=retract(p[3],h,density,inverseCapillary,rng.sample(),transferMass);
        if(!pair.satellite) continue;
        float z=2*rng.sample()-1, phi=6.28318530718f*rng.sample();
        float r=std::sqrt(std::max(0.f,1-z*z));
        Vec3 axis{r*std::cos(phi),r*std::sin(phi),z};
        // A newly separated lobe has no contact sweep of its own
        // yet. Restrict its birth interval to the clear trajectory.
        float interval=std::min(dt,flows.birthRadius(p,.22f*h)/pair.speed);
        if(!(interval>0)) continue;
        float q=pair.satellite/p[3];
        Marker tip=p;
        p[3]-=pair.satellite;
        tip[3]=pair.satellite;
        // The original translation is already integrated. Resolve only
        // the relative motion since pinch-off, within the contact skin.
        float age=interval*std::max(1.e-6f,rng.sample());
        float span=pair.speed*age;
        tip[7]=p[7]=-age;
        for(int a=0;a<3;++a) {
          p[a]-=axis[a]*(q*span);
          tip[a]+=axis[a]*((1-q)*span);
          p[a+4]-=axis[a]*(q*pair.speed);
          tip[a+4]+=axis[a]*((1-q)*pair.speed);
        }
        deliver(tip);
      }
    }
    if (affine) affine->resize(points.size());
  };
  for(int s=start;s<(boundary+1)*(steps/rigidSteps);) {
    if(cursor && progress && !progress(cursor->accepted)) {
      cursor->pause=Cursor::Pause{s,water.types,std::move(loads),std::move(path),std::move(initial)};
      break;
    }
    // A rejected pressure step or clearance sweep has not advanced
    // Jolt. A source can fail after bulk markers were written, so keep
    // their state until all incoming batches have also been accepted.
    auto prior=balance;
    auto oldReport=report ? *report:Projection{};
    auto previousLoads=loads;
    auto previousFinal=final;
    auto previousIssued=issued;
    auto previousTypes=water.types;
    std::vector<Marker> previous;
    std::vector<float> previousGas;
    std::vector<Affine> gradients;
    std::vector<uint32_t> indices;
    if(seeds) {
      previous=points;
      previousGas=gas;
      indices=slots;
      if(affine) gradients=*affine;
    }
    auto restore=[&] {
      if(seeds) {
        points=previous;
        gas=previousGas;
        slots=indices;
        if(affine) *affine=gradients;
      }
      issued=previousIssued;
      water.types=previousTypes;
      loads=previousLoads;
      final=previousFinal;
      balance=prior;
      if(report) *report=oldReport;
    };
    try {
      ports.clear();
      for(;;) {
        try {
          // A covered port can invalidate the sweep after timed
          // impulses were read. Publish only the accepted attempt.
          impact.clear();
          std::fill(pending.begin(),pending.end(),smoke::WaterHit{});
          interval(s);
          break;
        } catch(const FullPage &) {
          // An earlier inlet batch may have rejected crossings.
          // Recompute all ports together with the smaller queries.
          split=true;
          ports.clear();
          restore();
          if(intervals) (*intervals)[s].clear();
        } catch(const BlockedPort &) {
          // Each retry removes at least one crossing. Never halve the
          // step to get through a closed port.
          restore();
          if(intervals) (*intervals)[s].clear();
        }
      }
    } catch(const Error &e) {
      if(!intervals || steps>64 || (e.code!="liquid.projection" &&
         e.code!="liquid.clearance" && e.code!="liquid.coupling")) throw;
      restore();
      // Refine the remaining timeline. Each earlier impulse still
      // belongs to exactly the same rigid step on the doubled clock.
      intervals->resize(2*steps);
      for(int j=s;j>=0;--j) {
        auto part=std::move((*intervals)[j]);
        if(j==s) part.clear();
        for(auto &v:part) for(int a=0;a<3;++a) {
          v.impulse[a]*=.5f;
          v.moment[a]*=.5f;
        }
        (*intervals)[2*j]=part;
        (*intervals)[2*j+1]=std::move(part);
      }
      steps*=2;
      s*=2;
      dt=duration/steps;
      continue;
    }
    ++s;
    if(cursor) {
      cursor->transport.accept(steps);
      ++cursor->accepted;
    }
    if(s==(boundary+1)*(steps/rigidSteps)) break;
    // Prescribed tracks already include the complete pose at s/steps.
    for(size_t i=0;i<path.size();++i) if(bodies[i].followsDrift())
      for(int a=0;a<3;++a) {
        path[i].dx[a]+=dt*(final[i][a]+bodies[i].linear[a]);
        path[i].turn[a]+=dt*(final[i][a+3]+bodies[i].angular[a]);
      }
    for(size_t i=0;i<impact.size();++i)
      for(int a=0;a<6;++a) final[i][a]+=impact[i][a];
    initial=final;
  }
  if(cursor) {
    cursor->issued=issued;
    cursor->steps=steps;
  }
  return slots;
}

}
