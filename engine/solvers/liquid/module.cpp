// SPDX-License-Identifier: MIT OR Apache-2.0
#include "module.h"
#include "landing.h"
#include "liquid_step.h"
#include "gpu/frame_storage.h"
#include <algorithm>
#include <map>
#include <sstream>

namespace physika::liquid {
using namespace world;
void warm_liquid(Device &device) {
  std::vector<gpu::Kernel> kernels;
  kernels.push_back(world::Colliders::kernel());
  kernels.push_back(world::Colliders::face_kernel());
  kernels.push_back(liquidPressure());
  kernels.push_back({"liquid_step",embedded::liquid_step,{128,1,1},liquidBindings,gpu::Group::independent});
  device.warm_group(kernels);
}

namespace {
void check(bool valid) {
  if (!valid) throw Error("liquid.input","Invalid liquid source, schema or marker count",
                          "Check box dimensions, interval and voxel spacing");
}

// The contact page, directory upload and two readbacks coexist.
// Charge the complete allocations including backend page padding.
struct ContactBuffers {
  uint64_t timing, directory, shares, page;
  ContactBuffers(uint32_t bodies,uint32_t steps,uint32_t markers)
      : timing(Capacity::timingBytes(bodies,steps)), directory(32ull*bodies+timing),
        shares(2ull*markers*sizeof(ContactShare)), page(sizeof(Load)*bodies+directory+shares) {}
  gpu::Cost cost(const Device &device) const {
    gpu::Cost total{directory,0}; // CPU copy used to initialize the upload
    auto charge=[&](uint64_t bytes,Memory memory) {
      auto c=device.cost({bytes,memory});
      total.device+=c.device;
      total.host+=c.host;
    };
    charge(page,Memory::device);
    charge(directory,Memory::upload);
    charge(timing-16,Memory::readback); // just the rows, without the header
    charge(sizeof(uint32_t),Memory::readback);
    return total;
  }
};

struct Liquid final : Module {
  std::unique_ptr<gpu::FrameStorage> scratch;
  Projection reports[2]{};
  Balance balances[2]{};
  std::map<std::string,double> metrics(uint64_t serial) const override {
    auto &r=reports[serial&1];
    return {{"liquid_projection_fraction",balances[serial&1].error},
            {"liquid_wall_slip",balances[serial&1].slip},
            {"pressure_residual_divergence",r.residual},
            {"pressure_discarded_divergence",r.discarded}};
  }
  std::map<std::string,double> totals(uint64_t serial) const override {
    auto &b=balances[serial&1];
    double kg=source.profile.at("density")*.125*h*h*h;
    return {{"liquid_projections",double(b.projections)},{"liquid_iterations",double(b.iterations)},
            {"liquid_admitted_kg",b.admitted*kg},{"liquid_rejected_kg",b.rejected*kg},
            {"liquid_drained_kg",b.drain*kg},{"liquid_escaped_kg",b.escape*kg},
            {"liquid_wall_work_j",b.work}};
  }
  Record source;
  std::string name;
  float h;
  bool affine() const { return source.parameters.count("apic") && source.parameters.at("apic")!=0; }
  static constexpr const char *axes[]={"liquid.Cx","liquid.Cy","liquid.Cz"};
  std::vector<Record::LiquidBox> drains;
  Capacity caps;
  uint32_t seeds=0,initialCount=0,tileCeiling=UINT32_MAX;
  bool hasFlux=false, localMask=false;
  FlowBudget flows;
  std::shared_ptr<smoke::Feedback> feedback;
  Liquid(Record r, std::string n, std::shared_ptr<smoke::Feedback> f) : source(std::move(r)),name(std::move(n)),h(source.parameters.at("voxel")),feedback(std::move(f)) {
    for (auto &box:source.liquidBoxes)
      if (box.behavior=="OUTFLOW") drains.push_back(box);
    // Count quadrature before allocating a marker, even for a reservoir
    // whose initial fill is much bigger than its later inlet faces.
    uint64_t initial=0, feed=0, flux=0, entries=0;
    auto add=[&](uint64_t &sum,const Source &box,int axis) {
      uint64_t n=1;
      for(auto k:dimensions(box,axis)) {
        if(k>(UINT32_MAX/48-sum)/n)
          throw capacityError("Liquid source exceeds 32-bit contact buffer range");
        n*=k;
      }
      sum+=n;
      if(axis>=0) flux+=n;
    };
    initialEntries=drains.size()+1;
    initialBoxes([&](const Source &box,const Lattice *) {
      if(++initialEntries>UINT32_MAX/sizeof(FlowBox))
        throw capacityError("Liquid fill exceeds 32-bit source buffer range");
      add(initial,box,-1);
    });
    ports(source.liquidBoxes,[&](const Source &box,int axis,Section) {
      add(feed,box,axis);
      ++entries;
    });
    initialCount=uint32_t(initial);
    seeds=uint32_t(feed);
    hasFlux=flux!=0;
    flowEntries=2*entries+drains.size()+1;
    // A flux layer has two time centroids under gravity.
    // Reservoir slots instead refill with one sample each.
    uint64_t count=initial+feed+flux;
    // Budget secondary carriers separately from the physical fill.
    if(source.whitewater.types) count+=(count+1)/2;
    if(count>UINT32_MAX/48-markerBlock)
      throw capacityError("Liquid marker working set exceeds 32-bit contact range");
    // Only source support is wet at admission. Count the same [-2,+3]
    // halo as sparse transfer, sharing tiles between touching sources.
    // The tank limits subsequent growth, even when the entire dry
    // volume would exceed one storage binding.
    constexpr uint64_t limit=UINT32_MAX/(60*512);
    using Tile=std::array<int,3>;
    auto range=[&](Vec3 lo, Vec3 hi) {
      Tile lower{},upper{};
      uint64_t size=1;
      for(int a=0;a<3;++a) {
        double first=std::floor((std::floor(lo[a]/h)-2)/8);
        double last=std::floor((std::floor(hi[a]/h)+3)/8);
        if(!(first>=INT32_MIN/8 && last<=INT32_MAX/8-1 && first<=last))
          throw capacityError("Liquid grid coordinates exceed 32-bit range");
        size=std::min(limit+1,size*uint64_t(last-first+1));
        lower[a]=int(first);
        upper[a]=int(last);
      }
      return std::tuple{lower,upper,size};
    };
    if(source.liquidBounds) {
      auto &[lo,hi]=*source.liquidBounds;
      tileCeiling=uint32_t(std::get<2>(range(lo,hi)));
    }
    std::set<Tile> support;
    for(auto &box:source.liquidBoxes) if(box.behavior!="OUTFLOW") {
      auto span=region(box.center,box.size,0);
      auto [first,last,size]=range(span.lo,span.hi);
      if(size>limit) throw capacityError("Liquid source exceeds 32-bit pressure buffer range");
      for(int x=first[0];x<=last[0];++x)
        for(int y=first[1];y<=last[1];++y)
          for(int z=first[2];z<=last[2];++z) {
            support.insert({x,y,z});
            if(support.size()>limit)
              throw capacityError("Liquid source support exceeds 32-bit pressure buffer range");
          }
    }
    caps.tiles=std::max(1u,uint32_t(support.size()));
    caps.patches=Capacity::patchCapacity(caps.tiles);
    // Charge the first marker block and grow against remaining budgets.
    // For births cover all possible pressure rows on the initial tiles
    // so growth never needs uncharged graph memory on those tiles.
    if(seeds || source.whitewater.types)
      count=std::max<uint64_t>(count,(512ull*caps.tiles+47)/48);
    caps.markers=uint32_t(markerCapacity(std::max<uint64_t>(1,count)));
    pressurePlan=Capacity::hostBytes(512ull*caps.tiles,markerBound(),hasFlux);
  }
  uint32_t markerBound() const {
    // Without secondary births or a feed, markers can only disappear.
    return seeds || source.whitewater.types ? caps.markers:initialCount;
  }
  uint64_t initialEntries=0,flowEntries=0,pressurePlan=0;
  uint64_t rowBytes() const { return 52+(affine() ? sizeof(Affine):0); }
  uint64_t publishedCost(const WorldInfo &info) const {
    // Previous, current, held snapshots and a replacement during growth.
    return (3ull+info.held)*rowBytes();
  }
  // The world allocates its generation slots once. Account each slot
  // once, including leased generations and the first one after restore.
  std::map<const Table*,uint32_t> publishedRows;
  Capacity scratchCapacity(const Context &ctx,uint32_t receivers,uint64_t extraDevice) {
    // Only the declared plan is reserved. The world may have grown
    // another grid since the previous call, including after a restore.
    Capacity available=caps;
    available.wallPairs=receivers;
    auto &info=ctx.info;
    auto domains=std::count_if(ctx.intent.records.begin(),ctx.intent.records.end(),
                               [](auto &r){return r.kind=="liquid";});
    auto free=ctx.remaining/std::max<int64_t>(1,domains);
    auto &previous=ctx.previous->tables.at(name);
    publishedRows[&previous]=previous.capacity();
    // A large retained snapshot cannot finance unrelated scratch after
    // a drain. Credit at most the rows needed in that particular slot.
    auto outputs=[this,&info](uint32_t count) {
      uint64_t bytes=publishedCost(info)*count;
      for(auto &slot:publishedRows)
        bytes-=rowBytes()*std::min(count,slot.second);
      return bytes;
    };
    auto base=outputs(caps.markers);
    if(free>base) {
      auto links=ctx.previous->tables.at("links").count();
      auto binding=info.limits->binding_bytes;
      auto viscous=source.profile.at("viscosity")>0;
      auto grid=Capacity::gridBytes(caps.tiles,caps.markers,markerBound(),viscous);
      auto device=grid+(info.device_scratch-extraDevice);
      auto host=pressurePlan+free;
      auto markerBytes=[this,outputs](uint32_t markers) {
        return outputs(markers)+(344ull+(affine() ? 4*sizeof(Affine):0))*(markers-caps.markers);
      };
      available.extend(std::min(tileCeiling,Capacity::tileRange(binding,links)),
                       Capacity::markerRange(binding,receivers,feedback->drifts),
                       [this,markerBytes,viscous,host,device](uint32_t tiles,uint32_t markers) {
        auto bound=seeds || source.whitewater.types ? markers:initialCount;
        auto added=markers-caps.markers;
        // Match the readback growth on devices with local staging.
        uint64_t mask=localMask ? Capacity::maskBytes(512ull*(tiles-caps.tiles)):0;
        return Capacity::hostBytes(512ull*tiles,bound,hasFlux)+markerBytes(markers)<=host &&
               Capacity::gridBytes(tiles,markers,bound,viscous)+mask+
                   (352ull+(affine() ? 3*sizeof(Affine):0))*added<=device;
      });
      // Do not lend the same bytes to the marker grant and to mixed
      // wall pairs. The grant can only shrink as the grid grows.
      available.wallBudget=host-markerBytes(available.markers);
    }
    return available;
  }

  // Re-evaluate whole strata from their original lattice. Rounding a
  // new centre can otherwise put a seed on the other side of a wall.
  struct Lattice {
    Vec3 center,size;
    std::array<uint32_t,3> count,first{};
  };
  // Count and emit the same depth-first partition. Only unfinished
  // siblings along one path live here, even for a grid of thin drains.
  // The full seed and fragment arrays wait for the world memory grant.
  template<class Visit>
  void initialBoxes(Visit visit) const {
    struct Piece { Source box; Lattice grid; size_t next; };
    std::vector<Piece> pending;
    for(const auto &fill:source.liquidBoxes) {
      if(fill.behavior=="INFLOW" || fill.behavior=="OUTFLOW") continue;
      if(drains.empty() || fill.behavior!="GEOMETRY" || fill.velocity!=Vec3{}) {
        visit(fill,nullptr);
        continue;
      }
      pending.push_back({fill,{fill.center,fill.size,dimensions(fill,-1)},0});
      while(!pending.empty()) {
        auto current=pending.back();
        auto &box=current.box;
        auto &grid=current.grid;
        auto next=current.next;
        pending.pop_back();
        const auto n=dimensions(box,-1);
        for(;next<drains.size();++next) {
          const auto &sink=drains[next];
          double pitch[3],lo[3],hi[3];
          bool overlaps=true;
          for(int a=0;a<3;++a) {
            pitch[a]=double(box.size[a])/n[a];
            double d=(double(sink.center[a])-box.center[a])/pitch[a]+.5*n[a];
            double half=.5*sink.size[a]/pitch[a];
            lo[a]=std::max(0.,d-half);
            hi[a]=std::min(double(n[a]),d+half);
            overlaps &= lo[a]<hi[a];
          }
          if(!overlaps) continue;
          // Isolate whole strata first, then cut at the actual faces.
          auto part=current;
          part.next=next+1;
          for(bool exact:{false,true}) for(int a=0;a<3;++a) {
            auto slice=[&](double x,double y) {
              auto piece=part;
              auto &b=piece.box;
              b.center[a]=box.center[a]+.5*(x+y-n[a])*pitch[a];
              b.size[a]=(y-x)*pitch[a];
              auto &sample=piece.grid;
              sample.count[a]=grid.count[a];
              sample.first[a]=grid.first[a]+uint32_t(x);
              if(x!=std::floor(x) || y!=std::floor(y) || dimensions(b,-1)[a]!=y-x)
                sample.count[a]=0;
              return piece;
            };
            double first=std::floor(lo[a]),last=std::ceil(hi[a]);
            double l=exact ? first:0, r=exact ? last:n[a];
            double u=exact ? lo[a]:first, v=exact ? hi[a]:last;
            if(l<u) pending.push_back(slice(l,u));
            if(v<r) pending.push_back(slice(v,r));
            part=slice(u,v);
          }
          // The intersection is already drained. It still goes through
          // normal solid rejection and mass accounting exactly once.
          current=part;
          break;
        }
        visit(box,&grid);
      }
    }
  }
  std::array<uint32_t,3> dimensions(const Source &box,int axis) const {
    std::array<uint32_t,3> count;
    for(int a=0;a<3;++a) {
      check(box.size[a]>0 && box.size[a]<=100000 && std::abs(box.center[a])<=100000 &&
            std::abs(box.velocity[a])<=100000);
      count[a]=a==axis ? 1 : std::max(1u,uint32_t(std::round(2*box.size[a]/h)));
    }
    return count;
  }

  InitialMemory initialMemory(const ContactBuffers &contacts,uint64_t links) const {
    const uint32_t markerLimit=caps.markers,tileLimit=caps.tiles;
    uint64_t cells=512ull*tileLimit;
    auto entries=std::max(initialEntries,flowEntries);
    uint64_t largest=std::max<uint64_t>({48ull*markerLimit+4,60*cells,56*(cells+links),
        contacts.page,caps.patches,entries*sizeof(FlowBox),
        source.profile.at("viscosity")>0 ? 16ull*tileLimit*face_slots : 0});
    // Transfer and contact scratch, pressure hierarchy and staging.
    uint64_t device=Capacity::gridBytes(tileLimit,markerLimit,markerBound(),source.profile.at("viscosity")>0)+
                    pressureDevice*links+352ull*markerLimit+2ull*entries*sizeof(FlowBox)+2*sizeof(uint32_t);
    if(affine()) device+=3ull*markerLimit*sizeof(Affine);
    return {device,largest};
  }

  Declaration declare(const Intent &in, const WorldInfo &info) const override {
    auto n=in.initial.at("pieces").count();
    auto steps=std::max(in.substeps,in.keyed_substeps);
    check(info.device && info.limits && info.limits->bindings>=liquidBindings && n && uint64_t(n)*steps<=UINT32_MAX);
    Declaration d;
    d.where=Residency::gpu;
    d.resumable=true;
    d.reads={{"pieces","id"},{"knots","P"}};
    check(in.schemas.count(name));
    auto t=in.schemas.at(name);
    check(t.columns.size()==(affine() ? 11 : 8));
    if (affine()) for (auto axis:axes) {
      auto it=std::find_if(t.columns.begin(),t.columns.end(),[&](auto &c){return c.name==axis;});
      check(it!=t.columns.end() && it->type==Type::f32 && it->lanes==3 && it->roles==STATE);
      t.columns.erase(it);
    }
    for (auto &c:t.columns)
      check(c.roles==BOTH && (
            (c.lanes==1 && c.name=="liquid.id" && c.type==Type::u64) ||
            (c.lanes==1 && c.name=="liquid.phase" && c.type==Type::u32) ||
            (c.type==Type::f32 &&
            ((c.lanes==3 && (c.name=="P" || c.name=="v")) ||
             (c.lanes==1 && (c.name=="liquid.weight" || c.name=="liquid.area" ||
                              c.name=="liquid.age" || c.name=="liquid.gas_volume"))))));
    d.owns.push_back(in.schemas.at(name));
    auto &q=d.demand;
    auto events=in.initial.at("links").count()+64ull*n;
    check(events<=UINT32_MAX/32);
    q.poses={h,n,n*steps,uint32_t(events),uint32_t(32*events)};
    if(in.clock.last()>=1ll<<31) throw capacityError("Liquid clock exceeds birth ID range");
    const uint32_t markerLimit=caps.markers,tileLimit=caps.tiles;
    // Collider uploads are batched. Declare the maximum query count for
    // this device, including scratch growth after the world is admitted.
    auto binding=info.limits->binding_bytes;
    auto samples=std::max(Capacity::markerRange(binding,n,steps),512*Capacity::tileRange(binding));
    // Authored meshes are measured by the collider plan. Only future
    // fracture pieces need a reserve before their geometry exists.
    q.colliders={h,in.initial.count("impact.sources") ? 8192u:0u,0,0,samples};
    // Each distance link can contribute one additional fine row.
    uint64_t links=in.initial.at("links").count();
    ContactBuffers contacts(n,steps,markerLimit);
    auto memory=initialMemory(contacts,links);
    auto largest=memory.largest;
    if(largest>std::min<uint64_t>(info.limits->binding_bytes,UINT32_MAX))
      throw Error("liquid.capacity","Liquid buffer needs "+std::to_string(largest)+
                  " bytes, above the device binding limit of "+std::to_string(info.limits->binding_bytes),
                  "Increase the voxel size or reduce the tank or source dimensions.");
    q.uploads=4ull<<20;
    auto entries=std::max(initialEntries,flowEntries);
    q.device=memory.device;
    // Host-visible staging is charged on the host too (116 B/marker).
    // Include the patch counter, source lattice, volume sums and staging.
    q.host=sizeof(uint32_t)+uint64_t(markerLimit)*344+3ull*entries*sizeof(FlowBox)
           +2*entries*(sizeof(FlowBox)+sizeof(Section))+uint64_t(seeds)*sizeof(Marker)
           +pressurePlan+1024*links;
    if(hasFlux) {
      // All ports share the seed indices. Charge the readback padding
      // here. The four bytes per cell are already in pressurePlan.
      auto bytes=Capacity::maskBytes(512ull*caps.tiles);
      auto mask=info.device->cost({bytes,Memory::readback});
      q.host+=uint64_t(seeds)*sizeof(Joint::Port)+mask.host-bytes;
      q.device+=mask.device;
      auto inlet=info.device->cost({8ull*seeds,Memory::upload});
      q.host+=inlet.host;
      q.device+=inlet.device;
    }
    // One birth ordinal per column and two samples with vector headroom
    // (batch index, packet index and distance). Only one quarter batch
    // is resident for readback, with at most one sample per seed.
    if(source.timesteps && seeds) {
      auto gaps=info.device->cost({sizeof(float)*std::min(seeds,65536u),Memory::readback});
      q.host+=13ull*seeds*sizeof(uint32_t)+gaps.host;
      q.device+=gaps.device;
    }
    auto buffers=contacts.cost(*info.device);
    q.device+=buffers.device;
    q.device-=contacts.shares; // already in the per-marker estimate
    q.host+=buffers.host;
    q.host+=intervalBytes(in.substeps,n);
    q.host+=uint64_t(n)*(sizeof(Mobility)+3*sizeof(Path)+112*sizeof(Twist));
    if (affine()) {
      // Upload, solver state and readback. On the host both transfer
      // buffers coexist with the marker gradients and vector headroom.
      q.host+=4ull*markerLimit*sizeof(Affine);
    }
    // A decoded field snapshot overlaps the upload and device buffers.
    // FrameStorage allocates both directly, outside the world upload ring.
    auto fieldBytes=fluid_field_capacity(in.tracks).bytes();
    q.device+=2*fieldBytes;
    q.host+=2*fieldBytes;
    uint64_t deviceBudget=info.limits->budget;
    if(info.device_budget) deviceBudget=std::min(deviceBudget,info.device_budget);
    uint64_t host=q.host+publishedCost(info)*markerLimit;
    if(q.device>deviceBudget || host>info.host_budget)
      throw Error("liquid.capacity","Liquid plan for "+std::to_string(markerLimit)+" markers and "+
                  std::to_string(tileLimit)+" tiles needs "+std::to_string(q.device>>20)+
                  " MiB device and "+std::to_string(host>>20)+" MiB host memory. Budgets are "+
                  std::to_string(deviceBudget>>20)+" MiB device and "+
                  std::to_string(info.host_budget>>20)+" MiB host",
                  "Increase the voxel size or reduce the tank or source dimensions.");
    return d;
  }
  void warm(Device &device) override {
    flows=budget();
    localMask=hasFlux && device.cost({Capacity::maskBytes(512ull*caps.tiles),Memory::readback}).device!=0;
    warm_liquid(device);
  }
  void release_scratch() override {
    scratch.reset();
  }
  void emit(FlowBudget &budget,const Source &box,int axis,Section section,const Lattice *grid=nullptr) const {
    auto size=box.size, centre=box.center, v=box.velocity;
    auto count=dimensions(box,-1);
    uint32_t total=1;
    float weight=1;
    for(int a=0;a<3;a++) {
      budget.speed=std::max(budget.speed,std::abs(v[a]));
      if(a==axis) {
        float pitch=size[a]/count[a];
        centre[a]-=std::copysign(.5f*(size[a]-pitch),v[a]);
        size[a]=pitch;
        count[a]=1;
        budget.rate=std::max(budget.rate,std::abs(v[a])/pitch);
      }
      if (count[a]>caps.markers/total) throw capacityError("Liquid source exceeds marker capacity");
      total*=count[a];
      weight*=2*size[a]/(h*count[a]);
    }
    check(weight>0);
    Vec3 edge{},first{},pitch{};
    for(int a=0;a<3;++a) {
      edge[a]=std::clamp(.5f-.22f*h*count[a]/size[a],0.f,.05f);
      pitch[a]=size[a]/(h*count[a]);
      first[a]=(centre[a]-.5f*size[a])/h+.5f*pitch[a];
    }
    auto &points=budget.seeds;
    budget.boxes.push_back({centre,axis<0 ? 0.f:v[axis],size,uint32_t(points.size()),count,uint32_t(axis+1)});
    budget.sections.push_back(section);
    // A fill at rest represents flat faces. Even jitter that cancels
    // in the trilinear deposit perturbs the reconstructed interface.
    bool jitter=box.behavior=="GEOMETRY" && v!=Vec3{};
    for(uint32_t i=0;i<total;i++) {
      Marker m{};
      auto index=i;
      auto offset=jitter ? stratum(count,i,edge,first,pitch) : Vec3{};
      for(int a=2;a>=0;a--) {
        m[a]=centre[a]+size[a]*((2.f*(index%count[a])+1.f-count[a]+2.f*offset[a])/(2.f*count[a]));
        if(grid && grid->count[a]) {
          auto j=grid->first[a]+index%count[a], n=grid->count[a];
          m[a]=grid->center[a]+grid->size[a]*((2.f*j+1.f-n)/(2.f*n));
        }
        index/=count[a];
        m[4+a]=v[a];
      }
      if (points.size()>=caps.markers) throw capacityError("Liquid source exceeds marker capacity");
      m[3]=weight;
      points.push_back(m);
    }
  }
  FlowBudget budget() const {
    FlowBudget result;
    result.seeds.reserve(seeds);
    ports(source.liquidBoxes,[&](const Source &b,int axis,Section section) {
      emit(result,b,axis,section);
    });
    result.index(h);
    add_sinks(result);
    return result;
  }
  void add_sinks(FlowBudget &result) const {
    for (auto &box:drains)
      result.boxes.push_back({box.center,0,box.size,0,{},0});
    if (source.liquidBounds) {
      auto &[lo,hi]=*source.liquidBounds;
      result.boxes.push_back({lo,0,hi,source.closed,{},1});
    }
  }
  void publish(Context &ctx,std::vector<Marker> &points, uint64_t tick=0,
               std::vector<uint32_t> rows={}, std::vector<Affine> gradients={}, std::vector<float> gas={}) {
    // The tick and original slot identify a birth
    // even when all older air particles have vented before a restart.
    check(tick<(1ull<<31));
    // Include resumed ticks and report one amount per reason for the bake.
    if(ctx.next.tick.k==ctx.intent.clock.last()) {
      auto &balance=balances[ctx.next.serial&1];
      auto withheld=[&](double weight,const char *why) {
        if(!weight) return;
        std::ostringstream text;
        text.precision(4);
        text<<"The inlet held back "<<weight*125.*h*h*h<<" L because "<<why<<".";
        ctx.next.warnings.push_back(text.str());
      };
      withheld(balance.blocked,"a solid blocked the opening");
      withheld(balance.full,"the closed tank was full");
    }
    auto *previous=tick ? &ctx.previous->tables.at(name) : nullptr;
    if (source.liquidBounds || !drains.empty()) {
      FlowBudget sinks;
      add_sinks(sinks);
      // Keep source slots paired with survivors across domain exits.
      size_t kept=0;
      for (size_t i=0;i<points.size();++i) {
        if (int kind=sinks.outlet(points[i])) {
          auto &balance=balances[ctx.next.serial&1];
          (kind==1 ? balance.drain:balance.escape)+=std::max(0.f,points[i][3]);
          continue;
        }
        points[kept]=points[i];
        if (!gas.empty()) gas[kept]=gas[i];
        if (!rows.empty()) rows[kept]=rows[i];
        if (!gradients.empty()) gradients[kept]=gradients[i];
        ++kept;
      }
      points.resize(kept);
    }
    auto &t=ctx.next.tables.at(name);
    if (points.size()>t.capacity()) ctx.grow(t,uint32_t(points.size()));
    publishedRows[&t]=t.capacity();
    t.resize(uint32_t(points.size()));
    auto p=t.get<float>("P",3),v=t.get<float>("v",3),w=t.get<float>("liquid.weight");
    auto area=t.get<float>("liquid.area"), age=t.get<float>("liquid.age");
    auto volume=t.get<float>("liquid.gas_volume");
    auto phase=t.get<uint32_t>("liquid.phase");
    auto ids=t.get<uint64_t>("liquid.id");
    if (affine()) for (int a=0;a<3;++a) {
      auto dst=t.get<float>(axes[a],3);
      for (uint32_t i=0;i<t.count();++i) {
        Vec3 value=i<gradients.size() && points[i][7]==0 ? gradients[i][a] : Vec3{};
        for (float x:value) check(std::isfinite(x));
        std::copy_n(value.data(),3,dst+3*i);
      }
    }
    auto old=previous ? previous->get<uint64_t>("liquid.id") : nullptr;
    for(uint32_t i=0;i<t.count();i++) {
      uint32_t row=rows.empty() ? i : rows[i];
      ids[i]=ParticleIds{old,previous ? previous->count() : 0}.at(tick,row);
      std::copy_n(points[i].data(),3,p+3*i);
      std::copy_n(points[i].data()+4,3,v+3*i);
      w[i]=std::max(0.f,points[i][3]);
      area[i]=std::max(0.f,-points[i][3]);
      volume[i]=gas.empty() ? 0.f:gas[i];
      age[i]=std::abs(points[i][7]);
      phase[i]=area[i]>0 ? (points[i][7]<0 ? 3u : 2u) : (points[i][7]<0 ? 4u : age[i]>0 ? 1u : 0u);
    }
  }
  void init(Context &ctx) override {
    balances[ctx.next.serial&1]={};
    FlowBudget initial;
    initial.seeds.reserve(initialCount);
    initial.boxes.reserve(initialEntries);
    initial.sections.reserve(initialEntries);
    initialBoxes([&](const Source &box,const Lattice *grid) {
      emit(initial,box,-1,{box.center,0},grid);
    });
    initial.sources=uint32_t(initial.boxes.size());
    add_sinks(initial);
    std::vector<Marker> points;
    if (!initial.seeds.empty()) {
      auto &gpu=*ctx.gpu;
      check(gpu.colliders!=nullptr);
      scratch=std::make_unique<gpu::FrameStorage>(*ctx.info.device);
      scratch->begin_frame();
      std::vector<Load> loads;
      advance(*scratch,points,gpu.step,*gpu.colliders,gpu.flush,h,0,0,{},1,0,
              source.profile.at("density"),ctx.intent.gravity,loads,0,{}, {},{},nullptr,nullptr,initial,&balances[ctx.next.serial&1],
              {},{},nullptr,nullptr,nullptr,UINT64_MAX,caps);
    }
    publish(ctx,points);
  }
  // Rounding a water interval count up to a rigid boundary adds at
  // most substeps-1. Above 128 each rigid step gets one interval.
  static uint64_t intervalCount(uint32_t steps) {
    return steps>128 ? steps : 127+steps;
  }
  static uint64_t intervalBytes(uint32_t steps,uint32_t bodies,uint32_t drifts=1) {
    // Only a lone free receiver can span several drifts per boundary.
    auto slots=drifts>1 ? drifts:bodies;
    return slots*2ull*sizeof(smoke::WaterHit)+uint64_t(bodies)*sizeof(size_t)+
           intervalCount(steps)*(sizeof(std::vector<smoke::WaterLoad>)+uint64_t(bodies)*sizeof(smoke::WaterLoad));
  }
  uint64_t extraIntervals=0;
  uint64_t retained() const override { return extraIntervals; }
  Cursor cursor;
  std::vector<Marker> points;
  std::vector<Affine> gradients;
  StepResult step(Context &ctx,const Tick &tick) override {
    // A keyed world can increase the rigid clock after admission.
    // Reserve its extra load storage before lending scratch to the grid.
    auto &t=ctx.previous->tables.at(name);
    uint64_t extraDevice=0;
    auto receivers=ctx.previous->tables.at("pieces").count();
    std::vector<Mobility> bodies;
    if(tick.dt.str()!="0") check(ctx.gpu->colliders!=nullptr);
    if(tick.dt.str()!="0" && (cursor.pause || !flows.seeds.empty() ||
         (feedback->boundary ? !points.empty() : t.count()!=0))) {
      auto pieces=receivers;
      auto planned=intervalBytes(ctx.intent.substeps,pieces);
      auto clock=replaySteps(*feedback);
      auto &service=*ctx.gpu->colliders;
      receivers=uint32_t(service.receivers().size());
      auto live=intervalBytes(clock,receivers,feedback->drifts);
      auto extra=live-std::min(live,planned);
      // Fracture creates new receivers between rigid boundaries.
      // Reserve any growth before the marker or pressure grid borrows it.
      auto steps=std::max(ctx.intent.substeps,ctx.intent.keyed_substeps);
      if(receivers>pieces || feedback->drifts>steps) {
        ContactBuffers current(receivers,feedback->drifts,caps.markers);
        if(current.page>std::min<uint64_t>(ctx.info.limits->binding_bytes,UINT32_MAX))
          throw capacityError("Liquid contact page exceeds the device binding limit");
        auto base=ContactBuffers(pieces,steps,caps.markers).cost(*ctx.info.device);
        auto need=current.cost(*ctx.info.device);
        extra+=need.host-std::min(need.host,base.host);
        extraDevice=need.device-std::min(need.device,base.device);
        if(extraDevice>ctx.info.device_scratch)
          throw capacityError("Not enough device memory for liquid contact receivers");
      }
      auto charge=[&](uint64_t bytes) {
        if(bytes>extraIntervals) {
          ctx.account(bytes);
          extraIntervals=bytes;
        }
      };
      charge(extra);
      for(size_t i=0;i<receivers;++i) bodies.push_back(receiver(service,*feedback,i));
      // A prescribed wall and a mobile receiver must both be present
      // to share recoil. Only then reserve space for mixed pairs.
      auto mobile=std::count_if(bodies.begin(),bodies.end(),[](auto &b){return b.inverseMass>0;});
      if(mobile && size_t(mobile)<bodies.size()) charge(extra+WallReactions::nodeBytes*bodies.size());
      feedback->intervals.reserve(intervalCount(clock));
    }
    const Capacity available=scratchCapacity(ctx,receivers,extraDevice);
    // Collider travel is measured on the finest shared grid.
    const float travel=ctx.gpu->wall_travel*(ctx.info.collider_h/h);
    uint32_t minimum=Sweep::subdivisions(travel);
    if(std::max<size_t>(t.count(),points.size())>available.markers)
      throw capacityError("Liquid state exceeds available scratch memory");

    if(!feedback->boundary && !cursor.pause) {
      cursor={};
      points.resize(t.count());
      cursor.gas.resize(t.count());
      auto p=t.get<float>("P",3),v=t.get<float>("v",3),w=t.get<float>("liquid.weight");
      auto area=t.get<float>("liquid.area"), age=t.get<float>("liquid.age");
      auto volume=t.get<float>("liquid.gas_volume");
      auto phase=t.get<uint32_t>("liquid.phase");
      for(uint32_t i=0;i<t.count();i++) {
        std::copy_n(p+3*i,3,points[i].data());
        std::copy_n(v+3*i,3,points[i].data()+4);
        points[i][3]=w[i]-area[i];
        cursor.gas[i]=volume[i];
        points[i][7]=(phase[i]==3 || phase[i]==4) ? -age[i] : age[i];
      }
      if (affine()) {
        gradients.resize(t.count());
        for (int a=0;a<3;++a) {
          auto data=t.get<float>(axes[a],3);
          for (uint32_t i=0;i<t.count();++i)
            std::copy_n(data+3*i,3,gradients[i][a].data());
        }
      }
    }
    auto dt=tick.dt.seconds();
    auto &report=reports[ctx.next.serial&1];
    auto &balance=balances[ctx.next.serial&1];
    if(!feedback->boundary && !cursor.pause) {
      report=reports[ctx.previous->serial&1];
      balance=balances[ctx.previous->serial&1];
    }
    if (tick.dt.str()=="0") {
      publish(ctx,points,tick.k,{},gradients,cursor.gas);
      return {};
    }

    auto &gpu=*ctx.gpu;
    auto &ids=gpu.colliders->receivers();
    std::vector<Load> loads(ids.size());
    std::vector<uint32_t> rows;
    // The previous advance (including a cancelled submission) has
    // crossed the world fence. Recycle only its private scratch pages.
    if (!scratch) scratch=std::make_unique<gpu::FrameStorage>(*ctx.info.device);
    scratch->begin_frame();
    if (!cursor.pause) {
      cursor.endpoint.clear();
      feedback->hits.clear();
    }
    if (cursor.pause || !points.empty() || !flows.seeds.empty()) {
      for(size_t i=0;i<ids.size();++i)
        if(!bodies[i].retired) loads[i].center=feedback->local_center(ids[i]);
      std::vector<smoke::Receiver> other(ids.size());
      for(size_t i=0;i<ids.size();++i) other[i].id=ids[i];
      rows=advance(*scratch,points,gpu.step,*gpu.colliders,gpu.flush,h,
              source.profile.at("viscosity"),dt,ctx.next.gravity,minimum,travel,
              source.profile.at("density"),ctx.intent.gravity,loads,tick.k,{t.get<uint64_t>("liquid.id"),t.count()},source.whitewater,
              fluid_fields(ctx.inputs,ctx.intent.assets,tick.k),affine() ? &gradients : nullptr,&report,flows,&balance,std::move(bodies),other,&feedback->intervals,&cursor,feedback.get(),
              ctx.remaining+pressurePlan,available,source.timesteps,gpu.liquid_progress,ctx.info.threads);
    }
    cursor.rows=std::move(rows);
    if(cursor.pause) return {StepResult::paused,{}};
    for(auto &load:loads) balance.work+=load.wallWork*0x1p-32;
    return {};
  }
  void finish_contacts(Context &ctx,bool more) override {
    if(ctx.next.tick.dt.str()=="0") return;
    if(!points.empty() && !cursor.endpoint.empty()) {
      if(!scratch) scratch=std::make_unique<gpu::FrameStorage>(*ctx.info.device);
      land(ctx,*scratch,points,flows,h,balances[ctx.next.serial&1],cursor,*feedback,more,
           affine() ? &gradients : nullptr);
    }
    // Once drained, there may be no further allocations to retire
    // the pages of a large projection. Return them at this fence.
    if(points.empty() && flows.seeds.empty()) release_scratch();
    if(!more) {
      if(source.timesteps && cursor.accepted>source.timesteps->maximum)
        ctx.next.warnings.emplace_back("Liquid needed more than Max Steps for motion, stability, contact or "
                                       "rigid body timing. Allow more steps or shorten the frame.");
      if(cursor.transport.capped)
        ctx.next.warnings.emplace_back("Max Steps limited the liquid CFL setting. Raise Max Steps for finer motion.");
      // Rigid has consumed the last interval. A later frame can have
      // fewer substeps or receivers and use that memory for markers.
      // Timed rows follow the keyed rigid clock independently of
      // pressure storage. A later frame may need the space for either.
      decltype(feedback->hits){}.swap(feedback->hits);
      if(extraIntervals || feedback->intervals.capacity()>intervalCount(ctx.intent.substeps)) {
        decltype(feedback->intervals){}.swap(feedback->intervals);
        extraIntervals=0;
        ctx.account(0);
      }
      publish(ctx,points,ctx.next.tick.k,std::move(cursor.rows),std::move(gradients),std::move(cursor.gas));
      cursor={};
      std::vector<Marker>().swap(points);
    }
  }

  void checkpoint_device(Checkpoint &io, DeviceContext &, Generation &g) override {
    io(reports[g.serial&1]);
    io(balances[g.serial&1]);
  }
  // The world serializes all particle columns, including marker order.
  void checkpoint(Checkpoint &,Context *) override {}
};
}
InitialMemory initial_memory(Record source) {
  Liquid plan(std::move(source),"",nullptr);
  return plan.initialMemory(ContactBuffers(1,1,plan.caps.markers),0);
}
std::unique_ptr<Module> create(Record r,std::string name,std::shared_ptr<smoke::Feedback> feedback) {
  return std::make_unique<Liquid>(std::move(r),std::move(name),std::move(feedback));
}
}
