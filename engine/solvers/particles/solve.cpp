// SPDX-License-Identifier: MIT OR Apache-2.0
#include "particle_step.cpp"
#include "cache.h"
#include "prescribe.h"
#include "gpu/device.h"
#include "particle_step.h"
#include "kernels/colliders/triangle_sweep.h"
#include "world/field_record.h"
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>


namespace physika::particles {
using sweep::V;
using sweep::Surface;
using U = uint32_t;
using Path = std::filesystem::path;

struct Settings {
  U magic,count,frames,steps,seed,mode,useRadius,sizeMass,loops;
  float dt,mass,drag,damping,brownian,speed,accel,space;
  V gravity;
  U evaluation;
  float fuzz,turn,bank,pitch,landing;
};
struct Life { float birth,death,lifetime; };
struct Emission { V offset,delta,inherited; };

static_assert(sizeof(Settings)==104 && sizeof(Life)==12 && sizeof(V)==12 && sizeof(sweep::Triangle)==84);
static void require(bool ok) {
  if (!ok) throw std::runtime_error("Invalid particle stream. Re-export the emitter.");
}
template<typename T> static void read(std::istream &in,T *data,size_t n=1) {
  in.read(reinterpret_cast<char*>(data),sizeof(T)*n);
}
static U count(std::istream &in,U limit) {
  U n;
  read(in,&n);
  require(n<=limit);
  return n;
}
static world::Forces fields(std::istream &in,U frame,bool &random) {
  world::Forces forces{};
  for (U n=count(in,4096); n; --n) {
    Field f{};
    in>>f.type>>f.shape>>f.falloff>>f.side>>f.inverse_square>>f.global>>f.seed
      >>f.fps>>f.weight>>f.strength>>f.damping>>f.flow>>f.size>>f.noise;
    for(auto &x:f.origin) in>>x;
    for(auto &x:f.axis) in>>x;
    for(auto r:{&f.distance,&f.radial}) in>>r->minimum>>r->maximum>>r->power;
    require(in.get()=='\n' && !f.host_sampled() && (!f.stride() || f.shape.rfind("PARTICLE_",0)==0) && f.type!="GRID");
    if(f.type=="TURBULENCE") read(in,f.permutation.data(),256);
    std::vector<V> geometry;
    if(f.stride()) {
      geometry.resize(3ull*count(in,10000000));
      read(in,geometry.data(),geometry.size());
      f.geometry={reinterpret_cast<const std::byte*>(geometry.data()),geometry.size()};
    }
    random |= f.noise>0;
    world::append_field(forces,f,0,frame);
  }
  return forces;
}
struct Rule { U kind; V target; float distance; V velocity; };

// The frame stays integral. Only the two endpoints of a life are stored
// as native cache floats. Clip them relative to the current frame in Slang.
struct Params {
  Settings settings;
  U frame,randomSeed,nodes,rules,fields,ranked,pass,base,sub,sources;
};
static_assert(sizeof(Params)==144 && sizeof(Rule)==32);

static void checkStep(U code) {
  if(!code) return;
  if(code==4) throw core::Error("particles.nonfinite","Particle motion exceeded numeric range.",
                               "Reduce particle speeds or field strengths and check particle mass.");
  throw core::Error("particles.contact",code==2 ? "Too many particle impacts in one step."
                                                : "Could not resolve continuous particle contact.",
                    "Check for intersecting or collapsing colliders and increase subframes.");
}

// Each independent range gets its own fault word.
static void hostStep(GlobalParams_0 bindings,U n,U workers) {
  U groups=(n+127)/128;
  auto run=[&](U j) {
    U error=0;
    auto local=bindings;
    local.errors_0={&error,1};
    ComputeVaryingInput range{};
    range.startGroupID.x=j*groups/workers;
    range.endGroupID.x=(j+1)*groups/workers;
    range.endGroupID.y=range.endGroupID.z=1;
    particle_step(&range,nullptr,&local);
    return error;
  };
  std::vector<std::future<U>> jobs;
  for(U j=1;j<workers;++j) jobs.push_back(std::async(std::launch::async,run,j));
  U error=run(0);
  for(auto &job:jobs) error=std::max(error,job.get());
  checkStep(error);
}

// Inactive rows consume no random numbers. Once deaths can leave
// holes, rank the surviving draws in cache order for either executor.
static void drawRanks(const std::vector<Life> &life,const Params &cfg,U *rank) {
  U next=0;
  float from=float(cfg.sub)/cfg.settings.steps,to=float(cfg.sub+1)/cfg.settings.steps;
  float origin=float(cfg.frame-1);
  for(auto l:life) {
    *rank++=next;
    if(l.birth-origin<to && l.death-origin>from) ++next;
  }
}

// Balanced k-d tree over the current snapshot. Each internal median stores
// the split axis in the high two bits. Median visits and leaf ranges
// together cover every ordinal exactly once.
static void indexBirds(const V *points,U *order,U count) {
  std::iota(order,order+count,0u);
  auto split=[&](auto &self,U lo,U hi)->void {
    if(hi-lo<=12) return;
    sweep::Box box;
    for(U k=lo;k<hi;++k) box.add(points[order[k]]);
    auto span=box.hi-box.lo;
    U axis=span.x>span.y ? 0 : 1;
    if(span.z>span.axis(axis)) axis=2;
    U mid=(lo+hi)/2;
    std::nth_element(order+lo,order+mid,order+hi,[&](U a,U b){
      float x=points[a].axis(axis),y=points[b].axis(axis);
      return x==y ? a<b : x<y;
    });
    self(self,lo,mid);
    self(self,mid+1,hi);
    order[mid]|=axis<<30;
  };
  split(split,0,count);
}

// Both executors build the same index. Neighbour rules require a position
// snapshot per active substep. Other trajectories stay on the device.
class DeviceState {
  using Buf=std::unique_ptr<gpu::Buffer>;
  gpu::Device &d;
  const Settings &s;
  Buf p,v,nextP,nextV,life,size,flight,readFlight,error,readP,readV,readError;
  Buf previousP,previousV;
  std::future<void> writer;
  std::vector<Buf> staging;
  gpu::Chunks chunks;
  Buf allocate(size_t bytes,gpu::Memory mem=gpu::Memory::device) {
    return d.allocate({std::max<size_t>(4,bytes),mem});
  }
  gpu::Page upload(const void *data,size_t bytes) {
    auto &b=staging.emplace_back(allocate(bytes,gpu::Memory::upload));
    if(bytes) std::memcpy(b->mapped(),data,bytes);
    return b->view();
  }
  void run(bool keepInputs=false) {
    auto receipt=d.executor().run(chunks,d.completed(),0,{});
    d.wait(receipt.signal);
    d.executor().collect();
    chunks.clear();
    if(!keepInputs) staging.clear();
  }
 public:
  DeviceState(gpu::Device &device,const Settings &settings,const Points &positions,const Points &velocities,
              const std::vector<Life> &times,const std::vector<float> &sizes,
              const std::vector<Bird> &birds)
      :d(device),s(settings) {
    auto bytes=12ull*s.count;
    d.warm({"particle_step",gpu::embedded::particle_step,{128,1,1},16,gpu::Group::independent});
    gpu::Chunk init{"particle inputs",s.count,{}};
    auto seed=[&](const void *data,size_t n) {
      auto b=allocate(n);
      init.commands.push_back(gpu::Copy{upload(data,n),b->view()});
      return b;
    };
    p=seed(positions.data(),bytes);
    v=seed(velocities.data(),bytes);
    life=seed(times.data(),bytes);
    size=seed(sizes.data(),4ull*s.count);
    U zero=0;
    error=seed(&zero,4);
    flight=seed(birds.data(),birds.size()*sizeof(Bird));
    if(!birds.empty()) readFlight=allocate(birds.size()*sizeof(Bird),gpu::Memory::readback);
    nextP=allocate(bytes); nextV=allocate(bytes);
    readP=allocate(bytes,gpu::Memory::readback);
    readV=allocate(bytes,gpu::Memory::readback);
    previousP=allocate(bytes,gpu::Memory::readback);
    previousV=allocate(bytes,gpu::Memory::readback);
    readError=allocate(4,gpu::Memory::readback);
    init.commands.push_back(gpu::Barrier{});
    chunks.push_back(std::move(init));
    run();
  }
  void step(U frame,U previousSeed,U currentSeed,const Surface &surface,const std::vector<Emission> &motion,U ruleCount,const std::vector<U> &brain,
            const std::vector<Life> &times,bool ranked,
            const world::Forces &forces,bool neighbours,Take &take) {
    const auto &mesh=surface.triangles();
    const auto &tree=surface.nodes();
    static_assert(sizeof(Surface::Node)==36 && sizeof(Emission)==36);
    auto nodes=upload(tree.data(),tree.size()*sizeof(Surface::Node));
    auto source=upload(motion.data(),frame==1 ? motion.size()*sizeof(Emission) : 0);
    auto faces=upload(mesh.data(),mesh.size()*sizeof(sweep::Triangle));
    auto orders=upload(brain.data(),brain.size()*sizeof(U));
    auto records=upload(forces.records.data(),forces.records.size());
    auto payload=upload(forces.payload.data(),forces.payload.size());
    // Bound cold grids before timing feedback is available to the executor.
    U groups=std::min(d.limits().groups[0],neighbours ? 16u : 2048u);
    if(!mesh.empty()) groups=std::min(groups,32u);
    U width=128*groups;
    // Recycle an aligned parameter arena between bounded submissions.
    constexpr size_t batch=256;
    size_t alignment=d.limits().alignment;
    size_t stride=(sizeof(Params)+alignment-1)/alignment*alignment;
    auto params=allocate(stride*batch,gpu::Memory::upload);
    auto order=allocate(neighbours || ranked ? 4ull*s.count : 4,gpu::Memory::upload);
    for(U sub=0;sub<s.steps;++sub) {
      Params cfg{s,frame,sub+1==s.steps ? currentSeed : previousSeed,U(tree.size()),ruleCount,forces.count,ranked,
                 0,0,sub,U(motion.size())};
      auto dispatch=[&](U pass) {
        cfg.pass=pass;
        for(cfg.base=0;cfg.base<s.count;cfg.base+=width) {
          U count=std::min(width,s.count-cfg.base);
          if(chunks.size()==batch) run(true);
          auto page=params->view();
          page.offset+=stride*chunks.size();
          page.bytes=sizeof(cfg);
          std::memcpy(static_cast<char*>(params->mapped())+stride*chunks.size(),&cfg,sizeof(cfg));
          gpu::Pages pages{page,p->view(),v->view(),life->view(),size->view(),faces,
                           orders,records,payload,order->view(),nextP->view(),nextV->view(),flight->view(),error->view(),nodes,source};
          gpu::Dispatch call{"particle_step",{(count+127)/128,1,1},std::move(pages)};
          chunks.push_back({"particle step "+std::to_string(pass),count,{std::move(call),gpu::Barrier{}}});
        }
      };
      if(frame==1 && !sub && !motion.empty()) {
        dispatch(4);
        p.swap(nextP); v.swap(nextV);
      }
      if(ranked) {
        if(!chunks.empty()) run(true);
        drawRanks(times,cfg,static_cast<U*>(order->mapped()));
      }
      if(neighbours) {
        chunks.push_back({"flock positions",s.count,{gpu::Copy{p->view(),readP->view()},
          gpu::Copy{error->view(),readError->view()},gpu::Barrier{}}});
        run(true);
        checkStep(*static_cast<U*>(readError->mapped()));
        indexBirds(static_cast<const V*>(readP->mapped()),static_cast<U*>(order->mapped()),s.count);
      }
      dispatch(0);
      p.swap(nextP); v.swap(nextV);
      if(take.compress && sub+1==s.steps) dispatch(3);
    }
    gpu::Chunk publish{"particle publish",s.count,{gpu::Copy{(take.compress?nextP:p)->view(),readP->view()},
      gpu::Copy{(take.compress?nextV:v)->view(),readV->view()},gpu::Copy{error->view(),readError->view()}}};
    if(readFlight) publish.commands.push_back(gpu::Copy{flight->view(),readFlight->view()});
    publish.commands.push_back(gpu::Barrier{});
    chunks.push_back(std::move(publish));
    run();
    U code=*static_cast<U*>(readError->mapped());
    checkStep(code);
    finish();
    readP.swap(previousP); readV.swap(previousV);
    if(readFlight) {
      take.save(frame,previousP->mapped(),previousV->mapped(),take.compress,
                static_cast<const Bird*>(readFlight->mapped()));
      return;
    }
    writer=std::async(std::launch::async,[this,&take,frame] {
      take.save(frame,previousP->mapped(),previousV->mapped(),take.compress);
    });
  }
  void finish() {
    if(writer.valid()) writer.get();
  }
};

int solve(const Path &input,const Path &dir,int threads,bool gpuDevice) {
  std::ifstream in(input,std::ios::binary);
  in.exceptions(std::ios::badbit|std::ios::failbit);
  Settings s{};
  in.read(reinterpret_cast<char*>(&s),offsetof(Settings,gravity));
  U n=s.count;
  const bool prescribed=s.mode==0 || s.mode==3;
  const U magic=0x50303439;
  require((s.magic==magic || s.magic==magic+1) && n && n<=10000000 && s.frames && s.frames<=999999 &&
          s.steps && s.steps<=1024 && s.dt>0 && s.mass>0 && s.drag>=0 && s.damping>=0 &&
          s.mode<=3 && (s.mode!=2 || (s.speed>0 && s.space>0)));

  Points p(n),v(n);
  std::vector<float> size(n);
  std::vector<Life> life(n);
  read(in,p.data(),n); read(in,v.data(),n); read(in,size.data(),n); read(in,life.data(),n);
  std::vector<Emission> motion(count(in,s.frames));
  read(in,motion.data(),motion.size());
  float firstBirth=life.front().birth,firstDeath=life.front().death;
  for(auto l:life) {
    firstDeath=std::min(firstDeath,l.death);
    firstBirth=std::min(firstBirth,l.birth);
    if(!(l.birth>=1 && l.death>l.birth && l.lifetime>0 && std::isfinite(l.death) &&
         std::isfinite(l.lifetime) && std::abs(double(l.death)-l.birth-l.lifetime)*s.steps<=.5))
      throw core::Error("particles.time","Particle times cannot be represented in the native cache.",
                        "Move emission earlier or use a longer lifetime and fewer subframes.","life");
  }
  std::vector<Key> keys(count(in,4096));
  for(auto &key:keys) {
    read(in,&key.time); read(in,&key.hold);
    require(std::isfinite(key.time) && key.hold>=0);
  }
  require(s.mode==3 ? s.loops && keys.size()>=2 : keys.empty());
  require(!prescribed || motion.empty());
  if(s.mode==3) for(auto l:life)
    require(l.birth==firstBirth && l.lifetime==life.front().lifetime);
  auto device=gpuDevice ? gpu::open() : nullptr;
  std::vector<Bird> flight;
  std::vector<U> choices;
  if(s.mode==2) {
    read(in,&s.evaluation);
    read(in,&s.fuzz,5);
    require(s.evaluation<=2 && s.fuzz>=0 && s.turn>=0);
    flight.resize(n);
    read(in,flight.data(),n);
    if(s.evaluation==1) {
      choices.resize(1024+n);
      read(in,choices.data(),choices.size());
    }
  }
  Take take(input,dir,n,s.magic==magic+1,device ? device->limits().identity : "cpu",
            life.data(),p.data(),v.data(),s.frames,flight);
  if(prescribed) {
    for(U frame=1;frame<=s.frames;++frame) {
      Pose pose{n,0,n,0,{}};
      if(!s.mode) {
        read(in,p.data(),n);
        read(in,v.data(),n);
      }
      for(auto &key:keys) {
        key.targets.resize(count(in,10000000));
        require(!key.targets.empty());
        key.velocities.resize(key.targets.size());
        read(in,key.targets.data(),key.targets.size());
        read(in,key.velocities.data(),key.velocities.size());
      }
      if(frame<=take.completed) continue;
      if(s.mode && frame>=firstBirth) {
        // All keyed particles share a clock. Select the interval once,
        // then interpolate the two live targets for each particle.
        auto l=life.front();
        double to=std::min(double(frame),double(l.death));
        double phase=std::min(1.,(to-l.birth)/l.lifetime)*s.loops;
        float t=phase>=s.loops ? 1 : phase-std::floor(phase);
        size_t j=1;
        while(j+1<keys.size() && keys[j].time<t) ++j;
        auto &a=keys[j-1], &b=keys[j];
        float start=a.time+a.hold,span=b.time-start;
        require(span>0);
        pose.from=U(a.targets.size());
        pose.to=U(b.targets.size());
        pose.data[0]=std::clamp((t-start)/span,0.f,1.f);
        pose.data[1]=span*l.lifetime*s.dt/s.loops;
        prescribe(device.get(),pose,a,b,p,v);
      }
      take.save(frame,p.data(),v.data(),false,flight.data());
    }
    return 0;
  }
  std::vector<U> order;

  std::unique_ptr<DeviceState> state;
  if(device) state=std::make_unique<DeviceState>(*device,s,p,v,life,size,flight);
  U workers=std::min<U>(std::max(1,threads),1+(n-1)/4096);
  Points outP(device?0:n),outV(device?0:n);
  U currentSeed=0;
  for(U frame=1;frame<=s.frames;++frame) {
    read(in,&s.gravity);
    U previousSeed=currentSeed;
    if(s.mode==2 || s.brownian>0) read(in,&currentSeed);
    std::vector<sweep::Triangle> triangles(count(in,10000000));
    read(in,triangles.data(),triangles.size());

    bool random=s.brownian>0;
    auto forces=fields(in,frame,random);
    bool ranked=s.mode==1 && random && frame>firstDeath;
    std::vector<Rule> rules(count(in,1024));
    read(in,rules.data(),rules.size());
    for(auto &rule:rules) {
      U slot=rule.kind>>3,kind=rule.kind&7;
      require(s.mode==2 && (!slot || ((kind==2 || kind==3) && slot<=forces.count)));
    }
    if(frame<=take.completed) continue;
    // Before the first birth, a static emitter publishes the input state.
    // Moving emitters have a placement pass.
    if(frame<=firstBirth && motion.empty()) {
      take.save(frame,p.data(),v.data(),false,flight.data());
      continue;
    }
    bool neighbours=std::any_of(rules.begin(),rules.end(),[](const Rule &r) {
      return r.kind<=1 || (r.kind==4 && r.target.y>0);
    });
    std::vector<U> brain(8*rules.size()+choices.size());
    if(!rules.empty()) std::memcpy(brain.data(),rules.data(),rules.size()*sizeof(Rule));
    std::copy(choices.begin(),choices.end(),brain.begin()+8*rules.size());
    Surface surface(std::move(triangles),s.dt);
    if(state) {
      state->step(frame,previousSeed,currentSeed,surface,motion,U(rules.size()),brain,life,ranked,forces,neighbours,take);
      continue;
    }
    {
      auto &tree=surface.nodes();
      auto &mesh=surface.triangles();
      Params cfg{s,frame,0,U(tree.size()),U(rules.size()),forces.count,ranked,0,0,0,U(motion.size())};
      auto dispatch=[&](U pass) {
        cfg.pass=pass;
        GlobalParams_0 g{
          {(U*)&cfg,sizeof(cfg)/4},{(float*)p.data(),3*n},{(float*)v.data(),3*n},
          {(float*)life.data(),3*n},{size.data(),n},{(float*)mesh.data(),21*mesh.size()},
          {brain.data(),brain.size()},{(U*)forces.records.data(),forces.records.size()/4},
          {(U*)forces.payload.data(),forces.payload.size()/4},{order.data(),order.size()},
          {(U*)outP.data(),3*n},{(U*)outV.data(),3*n},{(float*)flight.data(),13*flight.size()},{},
          {(U*)tree.data(),9*tree.size()},{(float*)motion.data(),9*motion.size()}};
        hostStep(g,n,workers);
        if(pass==0 || pass==4) { p.swap(outP); v.swap(outV); }
      };
      if(frame==1 && !motion.empty()) dispatch(4);
      for(cfg.sub=0;cfg.sub<s.steps;++cfg.sub) {
        cfg.randomSeed=cfg.sub+1==s.steps ? currentSeed : previousSeed;
        if(ranked || neighbours) order.resize(n);
        if(ranked) drawRanks(life,cfg,order.data());
        if(neighbours) {
          indexBirds(p.data(),order.data(),n);
        }
        dispatch(0);
      }
    }
    take.save(frame,p.data(),v.data(),false,flight.data());
  }
  if(state) state->finish();
  return 0;
}
}
