// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world/colliders.h"
#include "solvers/liquid/coupling.h"
#include "solvers/liquid/contact.h"
#include "world/storage.h"
#include "solvers/pressure/solve.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace physika;
using namespace core;
using namespace world;
using namespace gpu;
void check(bool ok, int line) {
  if (!ok) throw std::runtime_error("collider test line " + std::to_string(line));
}
#define CHECK(x) check((x), __LINE__)
bool near(float x, float y) { return std::abs(x - y) < 0.0001f; }
constexpr Vec3 one{1, 1, 1};
constexpr Quat identity{0, 0, 0, 1};

void added_mass() {
  // The joint_water test exercises the coupled pressure system.
  liquid::Mobility body{};
  body.inverseMass=.25f;
  body.inverseInertia[0][0]=.5f;
  // End-of-interval free acceleration belongs in the same fixed
  // point. Static support must cancel gravity even on the first step.
  PressureLoad support{};
  support.linear[2]=4LL<<32;
  auto rest=liquid::recoil({body},&support,{{}},1,{0,0,-10},.1f);
  CHECK(near(rest[0][2],0));
  // Pin the origin one metre off centre along +y. A vertical impulse
  // at the COM can still turn the body, with I_x + m r^2 = 6.
  auto pinned=body;
  pinned.constrain({0,0,1,1,0,0});
  auto pivot=liquid::recoil({pinned},&support,{{}},1);
  CHECK(near(pivot[0][2],2.f/3) && near(pivot[0][3],-2.f/3));
  // A pure couple on two welded leaves must spin their common body.
  auto left=body,right=body;
  left.arm[1]=-1;
  right.arm[1]=1;
  PressureLoad loads[2]{};
  loads[0].linear[2]=-(1LL<<32);
  loads[1].linear[2]=1LL<<32;
  auto v=liquid::recoil({left,right},loads,{{},{}},0);
  CHECK(v[0][3]==1 && v[1][3]==1 && v[0][2]==-1 && v[1][2]==1);
}

struct Fixture {
  Device &device;
  Assets assets;
  std::vector<std::unique_ptr<Buffer>> storage;
  std::unique_ptr<Colliders> service;
  std::unique_ptr<world::Storage> arena;
  Views views;
  Chunks commands;
  uint64_t staged = 0;
  Step step{views, views, commands, [this](const View &v, ByteView src) {
              auto dst = v.pages.at(0);
              CHECK(dst.bytes >= src.size);
              dst.bytes = src.size;
              auto input = buffer(src.data, src.size, 1);
              staged += src.size;
              commands.push_back({"upload", uint32_t(src.size), {Copy{input.pages[0], dst}, Barrier{}}});
            }};
  explicit Fixture(Device &d) : device(d) {}
  View buffer(const void *data, size_t n, uint32_t stride) {
    auto &b =
        storage.emplace_back(device.allocate({n * stride, data ? Memory::upload : Memory::device}));
    if (data) std::memcpy(b->mapped(), data, n * stride);
    return {{b->view()}, n, stride, uint32_t(n)};
  }
  template <class T>
  View col(std::vector<T> data) {
    return buffer(data.data(), data.size(), sizeof(T));
  }
  template <class T>
  T *read(Page p) {
    auto &b = storage.emplace_back(device.allocate({p.bytes, Memory::readback}));
    commands.push_back({"read", uint32_t(p.bytes), {Copy{p, b->view()}, Barrier{}}});
    return static_cast<T *>(b->mapped());
  }
  void run() {
    auto receipt = device.executor().run(commands, device.completed(), 0, {});
    device.wait(receipt.signal);
    device.executor().collect();
    commands.clear();
  }
  void init(std::vector<Solid> list, ColliderDemand demand = {1, 16, 1024, 1024, 128, 24, 4},
            uint32_t groups=UINT32_MAX) {
    auto limits=device.limits();
    limits.groups[0]=std::min(groups,limits.groups[0]);
    service = colliders(assets, list, demand, limits);
    service->warm(device);
    arena = std::make_unique<world::Storage>(device, service->plan(), 0);
    views = arena->views(0, 0);
    Views encoded;
    for (auto &[hash, bytes] : assets.all()) encoded[hex(hash)] = buffer(bytes.data(), bytes.size(), 1);
    service->bake(step, encoded);
    CHECK(staged <= service->uploads(0).bake);
    staged = 0;
  }
  Poses pose(std::vector<Id> ids, std::vector<Vec3> p, uint32_t jump = 0) {
    Poses result{};
    auto n = ids.size();
    result.pieces = {uint32_t(n),
                     {{"id", col(ids)},
                      {"P", col(p)},
                      {"orient", col(std::vector<Quat>(n, identity))},
                      {"scale", col(std::vector<Vec3>(n, one))},
                      {"jump", col(std::vector<uint32_t>(n, jump))}}};
    return result;
  }
  struct Contact {
    float *d;
    Vec3 *n, *v;
    Id *id;
  };
  Contact points(float t, std::vector<Vec3> x, float reach=std::numeric_limits<float>::max()) {
    Contacts out{buffer(nullptr, x.size(), 4), buffer(nullptr, x.size(), 12),
                 buffer(nullptr, x.size(), 12), buffer(nullptr, x.size(), 8)};
    auto before = staged;
    out.reach=reach;
    service->points(step, t, col(x), uint32_t(x.size()), out);
    CHECK(staged - before <= service->uploads(0).points);
    return {read<float>(out.distance.pages[0]), read<Vec3>(out.normal.pages[0]),
            read<Vec3>(out.velocity.pages[0]), read<Id>(out.id.pages[0])};
  }
  std::pair<float *, float *> faces(float t, float previous = -1, bool liquid = false, uint32_t cache = 0,
                                    PressureLoad **reaction = nullptr, float h=1, float head=1, float dt=1) {
    Grid g({"wall", h, {}, 2});
    g.resize(2);
    int32_t keys[] = {-8, 0, 0, 0, 0, 0};
    std::copy_n(keys, 6, g.keys.get<int32_t>("keys", 3));
    g.rebuild();
    DeviceGrid grid{};
    grid.h = h;
    auto &dir = grid.directory;
    dir.keys = buffer(keys, 2, 12);
    dir.lookup = buffer(g.lookup.get<uint32_t>("lookup", 2), g.lookup.count(), 8);
    dir.size = col<uint32_t>({2, uint32_t(g.lookup.count() - 1)}).pages[0];
    if(liquid) grid.fields["wall_distance"]=buffer(nullptr,2,512*4);
    Walls out{buffer(nullptr, 2, face_slots * 4), buffer(nullptr, 2, face_slots * 4)};
    if(cache) {
      grid.fields["patches"]=buffer(nullptr,1+2*face_slots+cache*patch_words,8);
      auto &counter=grid.fields["patch_count"]=buffer(nullptr,1,4);
      uint32_t zero=0;
      step.upload(counter,{&zero,sizeof zero});
      service->faces(step,t,grid,out);
      out.substep=1;
      std::vector<float> twist(20);
      twist[6]=2;
      service->correction(col(twist).pages.front(),0);
    }
    if (previous >= 0) {
      service->faces(step, previous, grid, out);
      out.substep = 1;
      out.retained = liquid;
    }
    auto before = staged;
    service->faces(step, t, grid, out);
    CHECK(staged - before <= service->uploads(2).faces);
    if(reaction) {
      // Apply a pressure difference to the central Y patch
      // alone. No record directory means every patch is recomputed.
      std::vector<float> pressure(1024),fraction(2*face_slots),flux(2*face_slots);
      pressure[512+cell(1,2,3)] = head;
      fraction[face_slots+negative_face(1,cell(1,3,3))] = 1;
      grid.fields["pressure"] = buffer(pressure.data(),2,512*4);
      grid.fields["fraction"] = buffer(fraction.data(),2,face_slots*4);
      grid.fields["volume"] = buffer(flux.data(),2,face_slots*4);
      auto loads=buffer(nullptr,1,sizeof(PressureLoad));
      PressureLoad zero{};
      step.upload(loads,{&zero,sizeof zero});
      service->integrate(step,t,grid,dt,loads,nullptr);
      *reaction=read<PressureLoad>(loads.pages[0]);
    }
    if(cache) service->correction({},0);
    return {read<float>(out.solid_frac.pages[0]), read<float>(out.solid_vel.pages[0])};
  }
};

// A closed room split by two thin panels at the sparse tile seam. Compare
// the GPU wrench with independent quadrature of the projected pressure.
void room(Device &device) {
  device.warm_group(pressure::Solver::kernels());
  auto run = [&](bool open, float expansion) {
    Fixture f(device);
    auto half = f.assets.insert(encode_shape({"BOX",2,{.05f,2,4}}));
    auto panel = f.assets.insert(encode_shape({"BOX",2,{.05f,.5f,1}}));
    auto empty=f.assets.insert(encode_shape({"EMPTY",2,{}}));
    f.init({{1,half,one,0},{4,empty,one,0},{2,half,one,0},{3,panel,one,0}});
    CHECK(f.service->receivers()==std::vector<Id>({1,2,3}));
    auto pose=f.pose({1,2,3},{{-.5f,1.5f,3.5f},{-.5f,open ? 15.5f : 5.5f,3.5f},{2.5f,5.5f,3.5f}});
    pose.pieces.columns.at("scale")=f.col<Vec3>({one,one,{1,2,1}});
    pose.pieces.columns.at("orient")=f.col<Quat>({identity,identity,{0,0,1,0}});
    f.service->prepare(f.step,{pose,pose,1,{}});
    Grid host({"room",1,{},2});
    host.resize(2);
    int32_t keys[]={-8,0,0,0,0,0};
    std::copy_n(keys,6,host.keys.get<int32_t>("keys",3));
    host.rebuild();
    DeviceGrid grid{};
    grid.h=1;
    auto& dir=grid.directory;
    dir.keys=f.buffer(keys,2,12);
    dir.lookup=f.buffer(host.lookup.get<uint32_t>("lookup",2),host.lookup.count(),8);
    dir.size=f.col<uint32_t>({2,uint32_t(host.lookup.count()-1)}).pages[0];
    auto& v=grid.fields;
    v["fraction"]=f.buffer(nullptr,2,6912);
    v["wall"]=f.buffer(nullptr,2,6912);
    f.service->faces(f.step,.5f,grid,{v["fraction"],v["wall"]});
    auto covered=f.read<float>(v["fraction"].pages[0]);
    f.run();
    std::vector<float> aperture(3456), mac(3456), rhs(1024);
    for (int tile=0;tile<2;++tile) for (int k=0;k<512;++k) {
      for (int a=0;a<3;++a) {
        auto j=1728*tile+512*a+k;
        if (((k>>(3*a))&7) || (tile && !a)) aperture[j]=1-covered[j];
      }
    }
    rhs[cell(-2,5,3)]=expansion;
    v["aperture"]=f.buffer(aperture.data(),2,6912);
    v["mac"]=f.buffer(nullptr,2,6912);
    f.step.upload(v["mac"],{mac.data(),mac.size()*4});
    v["expansion"]=f.buffer(rhs.data(),2,2048);
    v["pressure"]=f.buffer(nullptr,2,2048);
    pressure::Solver solver{device};
    constexpr float dt=.125f;
    solver.solve(f.step,grid,dt,1.2f);
    // Supply a known flux independent of the pressure solution to
    // verify that coupling reads whole-face flux, not open-face speed.
    // Raw expansion at the panel must not change work when the
    // projected field is uniform (zero compatible divergence).
    std::fill(rhs.begin(),rhs.end(),1.f);
    f.step.upload(v["expansion"],{rhs.data(),rhs.size()*4});
    std::vector<float> flux(3456, .375f);
    v["volume"]=f.buffer(flux.data(),2,6912);
    auto loads=f.buffer(nullptr,3,sizeof(world::PressureLoad));
    uint32_t zero[72]{};
    // The rotated panel has an off-axis centre of mass at y=5.25.
    float offset=.125f;
    std::memcpy(zero+2*24+14,&offset,sizeof(offset));
    f.step.upload(loads,{zero,sizeof(zero)});
    f.service->integrate(f.step,.5f,grid,dt,loads,nullptr);
    auto p=f.read<float>(v["pressure"].pages[0]);
    auto w=f.read<int64_t>(loads.pages[0]);
    f.run();
    // The panel behind the seam spans y=5,6 and z=3,4.
    double force=0, my=0, mz=0, closing=0, magnitude=0;
    for (int y=5;y<=6;++y) for (int z=3;z<=4;++z) {
      double j=dt*(p[512+cell(2,y,z)]-p[512+cell(3,y,z)]);
      force+=j;
      closing+=std::max(0.,j*.375);
      magnitude+=std::abs(j);
      my+=(z-3.5)*j;
      mz-=(y-5.25)*j;
    }
    CHECK(std::abs(force-w[24]*0x1p-32)<1.e-6);
    CHECK(std::abs(my-w[28]*0x1p-32)<1.e-6);
    CHECK(std::abs(mz-w[29]*0x1p-32)<1.e-6);
    CHECK(std::abs(closing-w[32]*0x1p-32)<1.e-6);
    CHECK(std::abs(magnitude-w[33]*0x1p-32)<1.e-6);
    if (!expansion) for (int i=0;i<3;++i)
      for (int j=0;j<6;++j) CHECK(!w[12*i+j]);
    if (open) {
      // All 64 patches contribute less than half a 32-bit fractional
      // work unit each. Their sum must survive the reduction.
      std::fill(mac.begin(),mac.end(),1.e-8f);
      f.step.upload(v["volume"],{mac.data(),mac.size()*4});
      f.step.upload(loads,{zero,sizeof(zero)});
      f.service->integrate(f.step,.5f,grid,dt,loads,nullptr);
      auto tiny=f.read<uint32_t>(loads.pages[0]);
      f.run();
      double work=tiny[64]*0x1p-32+tiny[68]*0x1p-64;
      CHECK(work>0 && std::abs(work-closing*1.e-8/.375)<1.e-14);

      // Static liquid supports the panel with no incident motion.
      // Check the pressure impulse directly. No gas closing-work
      // budget should be accumulated for liquid.
      std::fill(mac.begin(),mac.end(),0.f);
      std::fill(rhs.begin(),rhs.end(),0.f);
      for (int y=5;y<=6;++y) for (int z=3;z<=4;++z)
        rhs[512+cell(2,y,z)]=1.f;
      f.step.upload(v["pressure"],{rhs.data(),rhs.size()*4});
      v["aperture"]=v.at("volume");
      v["wall_distance"]=f.buffer(rhs.data(),2,2048);
      f.step.upload(v["volume"],{mac.data(),mac.size()*4});
      f.step.upload(loads,{zero,sizeof(zero)});
      f.service->integrate(f.step,.5f,grid,dt,loads,nullptr);
      auto head=f.read<int64_t>(loads.pages[0]);
      f.run();
      CHECK(std::abs(head[24]*0x1p-32-4*dt)<1.e-6);
      CHECK(head[32]==0 && head[33]==0);
    }
    return std::abs(force);
  };
  CHECK(run(false,0)==0);
  auto shielded=run(false,1), exposed=run(true,1);
  std::cout << "panel impulse sealed " << shielded << " breached " << exposed << std::endl;
  CHECK(shielded<1.e-6 && exposed>1.e-5);
}

void emitter_reach(Device &device) {
  Fixture f(device);
  auto shape = f.assets.insert(encode_shape({"SPHERE", 2, {1.f}}));
  f.init({{7, shape, one, 0, true}});
  auto pose = f.pose({7}, {{0, 0, 0}});
  f.service->prepare(f.step, {pose, pose, 1, {}});
  auto x = f.col<Vec3>({{.25f,0,0}, {1.49f,0,0}, {1.51f,0,0}, {1.5f,0,0}});
  Contacts out{f.buffer(nullptr,4,4), f.buffer(nullptr,4,12), f.buffer(nullptr,4,12),
               f.buffer(nullptr,4,12), 7, nullptr, 0, .5f};
  f.service->points(f.step, .5f, x, 4, out);
  auto id = f.read<uint32_t>(out.id.pages[0]);
  auto d = f.read<float>(out.distance.pages[0]);
  f.run();
  CHECK(id[0]==7 && near(d[0],-.75f));
  CHECK(id[3]==7 && near(d[1],.49f));
  CHECK(id[6]==0);
  CHECK(id[9]==7 && near(d[3],.5f));
}

// Force many slices and a short tail. The next batch and the second
// pose must not overwrite parameters still referenced by queued work.
void slicedPoints(Device &device) {
  Fixture f(device);
  constexpr uint32_t n=64*129+3;
  auto box=f.assets.insert(encode_shape({"BOX",2,{1,1,1}}));
  f.init({{1,box,one,0}}, {1,16,1024,1024,n}, 1);
  auto start=f.pose({1},{{0,0,0}}),end=f.pose({1},{{1,0,0}});
  f.service->prepare(f.step,{start,end,1,{}});
  std::vector<Vec3> x(n);
  for(uint32_t i=0;i<n;++i) x[i][0]=2+float(i)/n;
  auto first=f.commands.size();
  auto a=f.points(0,x),b=f.points(1,x);
  unsigned uploads=0,queries=0;
  for(auto i=first;i<f.commands.size();++i) {
    uploads+=f.commands[i].kind=="upload";
    queries+=f.commands[i].kind=="collider.points";
  }
  f.run();
  for(uint32_t i=0;i<n;++i) {
    CHECK(near(a.d[i],x[i][0]-1));
    CHECK(near(b.d[i],x[i][0]-2));
  }
  CHECK(queries==260 && uploads<queries);
}

// A tile can straddle a dispatch boundary. Keep the masks and contact
// planes on the original rows, including the partial last workgroup.
void orderedQueries(Device &device) {
  Fixture f(device);
  constexpr uint32_t count=137;
  auto box=f.assets.insert(encode_shape({"BOX",2,{1,1,1}}));
  f.init({{1,box,one,0}}, {1,16,1024,1024,count}, 1);
  auto pose=f.pose({1},{{0,0,0}});
  f.service->prepare(f.step,{pose,pose,1,{}});
  std::vector<Vec3> points(count);
  std::vector<std::array<float,8>> markers(count);
  std::vector<uint32_t> order(count),drift(3*count);
  for(uint32_t i=0;i<count;++i) {
    points[i][0]=i%3 ? 1.1f+.001f*i:4.f;
    markers[i][0]=points[i][0];
    order[i]=(37*i)%count;
  }
  drift.insert(drift.end(),order.begin(),order.end());
  auto x=f.col(points),v=f.col(drift),m=f.col(markers),rows=f.col(order);
  auto checkOrder=[&](bool sorted) {
    auto blocked=f.buffer(nullptr,count,4);
    f.service->stencils(f.step,1,1,m.pages[0],count,blocked.pages[0],sorted ? rows.pages[0]:Page{});
    auto d=f.buffer(nullptr,12*count+1,4),n=f.buffer(nullptr,count,28),u=f.buffer(nullptr,count,12);
    ContactExchange exchange;
    exchange.order=sorted ? 3*count:0;
    if(sorted) exchange.batch=17; // A contact page can fill between query slices.
    uint32_t reads=0;
    f.service->project(f.step,1,.25f,count,x.pages[0],v.pages[0],d.pages[0],n.pages[0],u.pages[0],
      [&](Page counter) {
        auto trapped=f.read<uint32_t>(counter);
        f.run();
        ++reads;
        return *trapped;
      },{},exchange);
    CHECK(reads==(sorted ? (count+16)/17:1));
    auto mask=f.read<uint32_t>(blocked.pages[0]);
    auto offset=f.read<Vec3>(d.pages[0]);
    f.run();
    for(uint32_t i=0;i<count;++i) {
      CHECK((mask[i]!=0)==(i%3!=0));
      CHECK(near(offset[i][0],i%3 ? 1.25f-points[i][0]:0.f));
    }
  };
  checkOrder(true);
  checkOrder(false);
}

void emitter_bounds(Device &device) {
  Fixture f(device);
  auto source = f.assets.insert(encode_shape({"BOX", 2, {.1f,.1f,.1f}}));
  auto floor = f.assets.insert(encode_shape({"BOX", 2, {500.f,500.f,.1f}}));
  f.init({{1,source,one,0,true},{2,floor,one,0}}, {.05f,0,0,0,0});
  auto pose = f.pose({1,2}, {{8,0,0},{0,0,-100}});
  auto sweep = f.service->prepare(f.step, {pose,pose,1,{}});
  f.run();
  CHECK(sweep.emitters.size()==1 && sweep.emitters[0].first==1);
  auto bounds=sweep.emitters[0].second;
  GridDecl grid{"fire.0",.1f,{}};
  grid.clip=std::array<Key,2>{{{80,-4,-4},{95,4,4}}};
  auto range=bounds->tiles(.05f,grid,0);
  CHECK(range && (*range)[0][0]==80 && (*range)[1][0]==80);
  grid.clip=std::array<Key,2>{{{0,-4,-4},{7,4,4}}};
  CHECK(!bounds->tiles(.05f,grid,0));
}

void returning(Device &device, uint32_t capacity) {
  Fixture f(device);
  auto shape = f.assets.insert(encode_shape({"BOX", 2, {.05f, 2, 2}}));
  Id id = (1ull << 42) + 3;
  f.init({{id, shape, one, 0}}, {1, 0, capacity, capacity, 4});
  auto start = f.pose({id}, {{-10.5f, 3, 3}});
  auto end = start;
  end.knots = {1,
               {{"id", f.col<Id>({id})},
                {"P", f.col<Vec3>({{9.5f, 3, 3}})},
                {"frac", f.col<float>({.5f})},
                {"orient", f.col<Quat>({identity})}}};
  auto sweep = f.service->prepare(f.step, {start, end, 2, {}});
  CHECK(f.staged <= f.service->uploads(0).prepare);
  auto required = f.read<uint32_t>(sweep.required);
  auto steps = f.read<float>(sweep.travel);
  auto count = f.read<uint32_t>(sweep.tiles.count);
  auto keys = f.read<Key>(sweep.tiles.origins.pages[0]);
  f.run();
  CHECK(*steps == 40 && required[0] == 0 && required[1] == required[2] && required[1] > 1);
  CHECK(*count == std::min(capacity, required[1]));
  if (required[1] > capacity) return;
  for (int x = -16; x <= 8; x += 8) CHECK(std::find(keys, keys + *count, Key{x, 0, 0}) != keys + *count);
  auto topology = sparse({"swept", 1, {}, capacity}, capacity, device.limits());
  topology->warm(device);
  world::Storage directory(device, topology->plan(), 0);
  f.views.merge(directory.views(0, 0));
  auto grid = topology->bind(f.views);
  auto need = f.buffer(nullptr, 1, 4);
  topology->rebuild(f.step, sweep.tiles, grid.directory, need.pages[0]);
  auto size = f.read<uint32_t>(grid.directory.size);
  auto away = f.points(.25f, {{0, 3, 3}});
  auto back = f.points(.75f, {{0, 3, 3}});
  auto [frac, vel] = f.faces(.25f, .15f);
  f.run();
  CHECK(*size == *count);
  CHECK(*away.id == id && near(*away.d, .45f) && near(away.n[0][0], 1));
  CHECK(near(away.v[0][0], 20) && near(back.v[0][0], -20));
  auto index = face_slots + negative_face(0, cell(0, 3, 3));
  CHECK(frac[index] == 1 && near(vel[index], 20));
  CHECK(frac[high_face(0, 3, 3)] == 0);
  f.service->prepare(f.step, {start, end, 2, {}});
  auto replay = f.faces(.25f);
  f.run();
  CHECK(!std::memcmp(frac, replay.first, 2 * face_slots * 4));
  CHECK(!std::memcmp(vel, replay.second, 2 * face_slots * 4));
  end = f.pose({id}, {{9.5f, 3, 3}}, 1);
  auto jump = f.service->prepare(f.step, {start, end, 2, {}});
  steps = f.read<float>(jump.travel);
  auto landed = f.points(.25f, {{9.5f, 3, 3}, {0, 3, 3}});
  f.run();
  CHECK(*steps == 0 && Sweep::subdivisions(*steps)==1 && landed.d[0] < 0 && landed.d[1] > 8 && landed.v[0] == Vec3{});
  // The predicted path still contains a parent broken by a rigid hit
  // at the previous boundary. It must no longer block a liquid query.
  std::vector<float> retired(20);
  retired[19]=1;
  f.service->correction(f.col(retired).pages.front(),0);
  auto removed=f.points(.75f,{{9.5f,3,3}});
  f.service->correction({},0);
  f.run();
  CHECK(!*removed.id);
  auto slow = f.service->prepare(f.step, {start, f.pose({id}, {{-10.25f,3,3}}), 2, {}});
  auto travel = f.read<float>(slow.travel);
  f.run();
  CHECK(*travel == .25f && Sweep::subdivisions(*travel)==1);
  // Birth midway through an interval. Sampling the earlier, empty interval
  // must preserve the sweep for later poses.
  Poses empty{};
  end.knots = {2, {{"id", f.col<Id>({id,id})},
                   {"P", f.col<Vec3>({{8.5f,3,3},{9.5f,3,3}})},
                   {"frac", f.col<float>({.5f,1.f})},
                   {"orient", f.col<Quat>({identity,identity})}}};
  f.service->prepare(f.step,{empty,end,1,{}});
  auto before=f.points(.25f,{{9,3,3}});
  auto after=f.points(.75f,{{9,3,3}});
  auto endpoint=f.points(1,{{9.5f,3,3}});
  f.run();
  CHECK(*endpoint.id==id && *endpoint.d<0);
  CHECK(!*before.id && *after.id==id && *after.d<0 && near(after.v[0][0],2));
  end = f.pose({id}, {{3.5f, 3, 3}}, 1);
  end.knots = {1, {{"id", f.col<Id>({id})},
                   {"P", f.col<Vec3>({{3.5f,3,3}})},
                   {"frac", f.col<float>({1.f})},
                   {"orient", f.col<Quat>({identity})}}};
  f.service->prepare(f.step,{empty,end,1,{}});
  auto justBefore=f.points(.99f,{{3.5f,3,3}});
  auto exact=f.points(1,{{3.5f,3,3}});
  // Zero travel alone cannot justify retaining liquid coverage.
  auto retained = f.faces(1, .99f, true);
  auto liquid = f.faces(1, -1, true);
  auto atBirth = f.faces(1, .99f);
  auto fresh = f.faces(1);
  f.run();
  CHECK(fresh.first[face_slots + negative_face(0, cell(4, 3, 3))] > 0);
  CHECK(liquid.first[face_slots + negative_face(0, cell(4, 3, 3))] > 0);
  CHECK(!std::memcmp(retained.first, liquid.first, 2 * face_slots * 4));
  CHECK(!std::memcmp(atBirth.first, fresh.first, 2 * face_slots * 4));
  CHECK(!*justBefore.id && *exact.id==id && *exact.d<0);
}
void overlap(Device &device) {
  Fixture f(device);
  auto shape = f.assets.insert(encode_shape({"BOX", 2, {1, 1, 1}}));
  f.init({{5, shape, one, 0}, {2, shape, one, 0}});
  auto p = f.pose({2, 5}, {{-2, 2, 2}, {-2, 2, 2}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto a = f.points(.5f, {{-2, 2, 2}});
  auto [frac, v] = f.faces(.5f, .25f);
  f.run();
  CHECK(*a.id == 2 && near(*a.d, -1));
  auto index = negative_face(0, cell(-2, 2, 2));
  CHECK(frac[index] == 1 && v[index] == 0);
  // A stationary box shares its tile with a translating box. Preserve
  // the first surface while clearing the departing box's old faces.
  auto left = f.pose({2, 5}, {{-1, 2, 2}, {-7, 2, 2}});
  auto right = f.pose({2, 5}, {{-1, 2, 2}, {-5, 2, 2}});
  f.service->prepare(f.step, {left, right, 1, {}});
  auto cached = f.faces(1, 0);
  auto fresh = f.faces(1);
  f.run();
  CHECK(cached.first[negative_face(0, cell(-1, 2, 2))] == 1);
  CHECK(!std::memcmp(cached.first, fresh.first, 2 * face_slots * 4));
  CHECK(!std::memcmp(cached.second, fresh.second, 2 * face_slots * 4));
  auto q = f.pose({2, 5}, {{-2, 2, 2}, {20, 2, 2}});
  q.pieces.columns["orient"] = f.col<Quat>({{0, 0, 1, 0}, identity});
  f.service->prepare(f.step, {p, q, 1, {}});
  auto spin = f.points(.5f, {{-2, 3.5f, 2}});
  f.run();
  CHECK(near(*spin.d, .5f) && near(spin.v[0][0], -3.14159265f));
}
void releaseCorner(Device &device, bool slit, uint32_t groups=1) {
  Fixture f(device);
  // Floor and right wall are two faces of one shell. A narrowing
  // clearance below the box forces the marker to its right edge.
  // A seam just beside the contact is nearer than the actual side.
  // Its edge must not count as another wall.
  auto tank = slit ? f.assets.insert(encode_shape({"MESH", 2, {
      -8,0,-.125f, 2.25f,-8,-.125f, 2.25f,8,-.125f,
      -8,.675f,-.025f, 8,.675f,-.025f, 0,8,-.025f,
      -8,-.675f,-.025f, 8,-.675f,-.025f, 0,-8,-.025f}}))
      : f.assets.insert(encode_shape({"MESH", 2, {
      -8,0,-.125f, 3.002f,-8,-.125f, 3.002f,8,-.125f,
      3.002f,-8,-.125f, 8,0,-.125f, 3.002f,8,-.125f,
      4.125005f,-8,-8, 4.125005f,8,-8, 4.125005f,0,8}}));
  auto box = f.assets.insert(encode_shape({"BOX", 2, {2.25f, 5, 1}}));
  f.init({{1, tank, one, .25f}, {2, box, one, 0}}, {1,16,1024,1024,128,24,4}, groups);
  auto pose = f.pose({1, 2}, {{0,0,0}, {0,0,2.75f}});
  f.service->prepare(f.step, {pose, pose, 1, {}});
  // Force eight full exit searches and a tail. Even on a cold device
  // the scheduler must be able to submit a single slice.
  constexpr uint32_t rows=66;
  std::vector<Vec3> positions(rows,{1,0,.8f});
  positions[0]={0,0,7};
  auto x=f.col(positions), v=f.col(std::vector<Vec3>(rows));
  auto d=f.buffer(nullptr,1,48*rows+4), n=f.buffer(nullptr,rows,28), u=f.buffer(nullptr,rows,12);
  uint32_t slices=0;
  f.service->project(f.step,1,1,rows,x.pages[0],v.pages[0],d.pages[0],n.pages[0],u.pages[0],
    [&](Page counter) {
      for(auto &chunk:f.commands) if(chunk.kind=="collider.release") {
        auto &call=std::get<Dispatch>(chunk.commands.front());
        CHECK(chunk.units==8*call.groups[0]);
        if(groups==1) CHECK(chunk.independent && chunk.units==8);
        slices+=call.groups[0];
      }
      auto count=f.read<uint32_t>(counter);
      f.run();
      CHECK(*count==rows-1);
      return *count;
    });
  CHECK(slices==9);
  auto offset = f.read<float>(d.pages[0]), normal = f.read<float>(n.pages[0]);
  f.run();
  CHECK(offset[0] == 0 && offset[1] == 0 && offset[2] == 0);
  // Trapped rows are appended in device order. Check every result
  // so an omitted tail cannot hide behind a successful counter read.
  for(uint32_t i=1;i<rows;++i) {
    auto shift=offset+3*i, first=normal+3*i, second=shift+3*rows;
    CHECK(near(shift[0],2));
    if(slit) {
      // These two coplanar lips constrain opposite horizontal directions.
      CHECK(near(shift[2],.075f));
      CHECK(near(std::abs(first[1]),.6f) && near(first[1],-second[1]));
    } else {
      CHECK(near(shift[2],.2f));
      CHECK(near(first[0]+second[0],-1) && near(first[2]+second[2],1));
    }
  }
}
void obliqueCorner(Device &device) {
  Fixture f(device);
  auto slab=f.assets.insert(encode_shape({"BOX",2,{1,4,4}}));
  f.init({{1,slab,one,0},{2,slab,one,0}});
  // The diagonal is hit first. Its tangential slide hits the axial
  // plane within the same sweep. Both contacts must remain active.
  float c=std::sqrt(.5f), d=(1.98f-.1f*c)*c;
  auto pose=f.pose({1,2},{{-1.9f,0,0},{-d,-d,0}});
  pose.pieces.columns["orient"]=f.col<Quat>({identity,{0,0,std::sin(.39269908f),std::cos(.39269908f)}});
  f.service->prepare(f.step,{pose,pose,1,{}});
  auto x=f.col<Vec3>({{}}),v=f.col<Vec3>({{-1,0,0}});
  auto offset=f.buffer(nullptr,1,52),n=f.buffer(nullptr,1,28),u=f.buffer(nullptr,1,12);
  f.service->project(f.step,1,1,1,x.pages[0],v.pages[0],offset.pages[0],n.pages[0],u.pages[0],
    [&](Page counter) {
      auto count=f.read<uint32_t>(counter);
      f.run();
      return *count;
    });
  auto q=f.read<float>(offset.pages[0]),h=f.read<float>(n.pages[0]);
  f.run();
  CHECK(near(q[0],.1f) && near(q[1],.02f/c));
  CHECK(near(h[0]+q[3],1+c) && near(h[1]+q[4],c));
}
void partitionedSlit(Device &device,bool sealed,float gap=.0001f,float floor=0) {
  Fixture f(device);
  auto press=f.assets.insert(encode_shape({"BOX",2,{2,1,2}}));
  auto divider=f.assets.insert(encode_shape({"BOX",2,{100,.075f,100}}));
  f.init({{1,press,one,0},{2,divider,one,0}});
  // The slit is either very thin but open or split by a partition
  // containing the unconstrained midpoint of the two contacts.
  // In the touching case rigid contact has already closed the slit
  // around the marker before the next liquid substep starts.
  auto pose=f.pose({1,2},{{0,sealed ? 1.8f : floor+1.f+gap,0},{0,sealed ? .375f : floor+8.f,0}});
  f.service->prepare(f.step,{pose,pose,1,{}});
  // Exercise a partial last workgroup and different winning directions.
  // Repeated symmetric points must choose the same exit, including ties.
  constexpr unsigned count=17;
  std::vector<Vec3> points(count);
  for(unsigned i=0;i<count;++i)
    points[i]={float(int(i%3)-1),sealed ? .05f : floor!=0 ? floor : gap==0 ? .000025f : gap*.25f,0};
  auto x=f.col(points),v=f.col(std::vector<Vec3>(count));
  auto d=f.buffer(nullptr,12*count+1,4),n=f.buffer(nullptr,count,28),u=f.buffer(nullptr,count,12);
  try {
    f.service->project(f.step,1,1,count,x.pages[0],v.pages[0],d.pages[0],n.pages[0],u.pages[0],
      [&](Page counter) {
        auto count=f.read<uint32_t>(counter);
        f.run();
        return *count;
      },{{-100,floor,-100},{100,floor+100,100},4,1});
  } catch(const Error &e) {
    CHECK(sealed && e.code=="liquid.clearance");
    return;
  }
  auto q=f.read<float>(d.pages[0]);
  f.run();
  CHECK(!sealed);
  for(unsigned i=0;i<count;++i) {
    CHECK(q[3*i+1]>.99f && std::hypot(points[i][0]+q[3*i],q[3*i+2])>2.f);
    for(unsigned a=0;a<3;++a) CHECK(q[3*i+a]==q[3*(i%3)+a]);
  }
}
void closingCorner(Device &device, bool reversal, bool corrected=false) {
  // The opposing plate is still 1.2 radii away at the predicted
  // endpoint. Its own travel leaves only .8, so slide out of the corner.
  Fixture f(device);
  auto slab=f.assets.insert(encode_shape({"BOX",2,{1,2,2}}));
  f.init({{1,slab,one,0},{2,slab,one,0}});
  auto a=f.pose({1,2},{{-2,0,0},{2.6f,0,0}});
  auto b=f.pose({1,2},{{-1.6f,0,0},{corrected ? 2.6f:2.2f,0,0}});
  if(reversal) {
    // Both endpoints clear the opposing plate, but the intermediate
    // impact knot obstructs the exit.
    b=a;
    b.knots={1,{{"id",f.col<Id>({2})},{"P",f.col<Vec3>({{1.95f,0,0}})},
                {"frac",f.col<float>({.5f})},{"orient",f.col<Quat>({identity})}}};
  }
  f.service->prepare(f.step,{a,b,1,{}});
  if(corrected) {
    // Only the liquid correction moves the second wall. Projection
    // must still see that velocity while looking one sample ahead.
    std::vector<float> path(40);
    path[20+6]=-.4f;
    f.service->correction(f.col(path).pages.front(),.4f);
  }
  auto x=f.col<Vec3>({{-.1f,0,0}}),v=f.col<Vec3>({{}});
  auto d=f.buffer(nullptr,1,52),n=f.buffer(nullptr,1,28),u=f.buffer(nullptr,1,12);
  f.service->project(f.step,0,1,1,x.pages[0],v.pages[0],d.pages[0],n.pages[0],u.pages[0],
    [&](Page counter) {
      auto count=f.read<uint32_t>(counter);
      f.run();
      CHECK(*count==1);
      return *count;
    },{{-10,-1,-1},{10,10,10},20,1});
  auto offset=f.read<float>(d.pages[0]);
  f.run();
  CHECK(offset[1]>2 || offset[2]>2);
}
// A barely tilted plate closes on a marker resting on the floor.
// The two large opposing loads have a small resultant on the marker.
enum class Support { fixed, mobile, tank, corner, animated, perpendicular, independent };
double squeezeRecoil(Device &device, Support support, double floorImpulse=0) {
  bool mobile=support==Support::mobile || support==Support::independent;
  bool tank=support==Support::tank, corner=support==Support::corner;
  Fixture f(device);
  auto slab=f.assets.insert(encode_shape({"BOX",2,{4,4,1}}));
  bool perpendicular=support==Support::perpendicular || support==Support::independent;
  auto plateShape=perpendicular ? f.assets.insert(encode_shape({"BOX",2,{1,4,4}})):slab;
  f.init({{1,slab,one,0},{2,plateShape,one,0}});
  constexpr float mass=.0018f, speed=.13f;
  float rise=support==Support::animated ? .5f : 0;
  float angle=corner ? .16f : .0056f;
  auto pose=[&](float dz) {
    if(perpendicular) {
      float retreat=dz/speed;
      return f.pose({1,2},{{0,0,-1-retreat},{-2-retreat,0,1}});
    }
    auto p=f.pose({1,2},{{1,0,tank ? -5.f:-1.f-rise*dz},{0,0,1+2/std::cos(angle)+dz}});
    p.pieces.columns["orient"]=f.col<Quat>({identity,{0,std::sin(angle/2),0,std::cos(angle/2)}});
    return p;
  };
  f.service->prepare(f.step,{pose(speed),pose(0),1,{}});
  struct Exchange {
    PressureLoad loads[2];
    uint32_t count,clock[3],body[2][8];
    liquid::ContactShare hits[3];
  } initial{};
  initial.body[0][0]=mobile;
  initial.body[1][0]=1+mobile;
  auto loads=f.buffer(nullptr,1,sizeof(initial));
  f.step.upload(loads,{&initial,sizeof(initial)});
  float point[]={0,0,1,1,0,corner ? -1.f : 0.f,0,0};
  auto marker=f.buffer(nullptr,1,sizeof(point));
  f.step.upload(marker,{point,sizeof(point)});
  auto x=f.col<Vec3>({{0,0,1}}),v=f.col<Vec3>({{}});
  auto d=f.buffer(nullptr,1,52),n=f.buffer(nullptr,1,28),u=f.buffer(nullptr,1,12);
  f.service->project(f.step,1,1,1,x.pages[0],v.pages[0],d.pages[0],n.pages[0],u.pages[0],
    [&](Page counter) {
      auto count=f.read<uint32_t>(counter);
      f.run();
      return *count;
    },{{-4,-1,0},{4,4,4},tank ? 16u : corner ? 4u : 0u,0,.002f},{marker.pages[0],loads.pages[0],mass,3});
  auto data=f.read<Exchange>(loads.pages[0]);
  auto projected=f.read<float>(marker.pages[0]);
  f.run();
  CHECK(data->count==(mobile ? 2u : tank || perpendicular ? 1u : 3u));
  if(corner) CHECK(near(projected[5],0));
  liquid::Mobility plate{},floor{};
  plate.group=1;
  plate.inverseMass=perpendicular ? 1./mass : 1./42;
  if(mobile) floor.inverseMass=perpendicular ? 1./(2*mass):1./42;
  liquid::Wrenches load(2);
  for(int k=0;k<2;++k) for(int a=0;a<3;++a) load[k][a]=data->loads[k].liquidImpulse(a);
  auto scale=liquid::contactFractions({floor,plate},load,data->hits,data->count,[=](unsigned){return mass;});
  liquid::WallReactions ledger;
  for(uint32_t i=0;i<data->count;++i) ledger.take(data->hits[i]);
  ledger.refund(data->loads,scale);
  if(perpendicular) {
    CHECK(near(projected[4],1) && near(projected[6],1));
    CHECK(near(scale[1],.5f));
    CHECK(near(scale[0],mobile ? 2.f/3 : 1.f));
    CHECK(near(data->loads[0].liquidImpulse(2)/mass,-1));
    double work=0;
    for(int k=0;k<2;++k) work+=scale[k]*data->loads[k].wallWork*0x1p-32;
    CHECK(near(work/mass,scale[0]+scale[1]));
    return 0;
  }
  CHECK(load[1][2]>mass*speed && (tank ? load[0][2]==0 : load[0][2]<-mass*speed));
  CHECK(scale[1]<1 && (!mobile || scale[0]==scale[1]));
  double energy=0;
  for(int a=0;a<3;++a) {
    double j=0;
    for(unsigned k=0;k<data->count;++k)
      if(data->hits[k].kind()==liquid::ContactShare::refund) j+=data->hits[k].impulse[a];
    if(corner && a==1) {
      CHECK(j==0); // The independent domain normal stops y without recoil.
      continue;
    }
    CHECK(std::abs(j+mass*(projected[4+a]-point[4+a]))<1.e-5);
    double v=projected[4+a]+(1-scale[1])*j/mass;
    // Domain planes have no load record. Compare the tank with the
    // identical fixed slab.
    double supportImpulse=scale[0]*data->loads[0].liquidImpulse(a);
    if(tank && a==2) supportImpulse=floorImpulse;
    CHECK(std::abs(mass*(v-point[4+a])+supportImpulse+scale[1]*load[1][a])<1.e-5);
    double w=scale[1]*load[1][a]*plate.inverseMass-(a==2 ? speed:0);
    double u=scale[0]*load[0][a]*floor.inverseMass;
    energy+=mass*v*v+42*(w*w+u*u);
  }
  double prescribed=-rise*speed*scale[1]*load[0][2];
  double work=0;
  for(int k=0;k<2;++k) work+=scale[k]*data->loads[k].wallWork*0x1p-32;
  CHECK(std::abs(work-(speed*scale[1]*load[1][2]+prescribed))<1.e-5);
  CHECK(energy<42*speed*speed+mass*point[5]*point[5]+2*prescribed);
  if(!tank) CHECK(near(data->loads[0].liquidImpulse(4),data->loads[0].liquidImpulse(2)));
  return data->loads[0].liquidImpulse(2);
}
void closingWedge(Device &device, float tilt, bool endpoint) {
  // At the end of the sweep a unit ball just fits. The intersection
  // travels five radii per sample. The final query has only the
  // incoming sample duration. It must still release along the slit.
  Fixture f(device);
  auto slab=f.assets.insert(encode_shape({"BOX",2,{4,4,1}}));
  f.init({{1,slab,one,0},{2,slab,one,0}});
  auto point=[&](float z) -> Vec3 { return {z*std::sin(tilt),0,z*std::cos(tilt)}; };
  auto rot=[](float a) -> Quat { return {0,std::sin(a/2),0,std::cos(a/2)}; };
  auto pose=[&](float dz) {
    auto p=f.pose({1,2},{point(-1),point(1+2/std::cos(.01f)+dz)});
    p.pieces.columns["orient"]=f.col<Quat>({rot(tilt),rot(tilt+.01f)});
    return p;
  };
  auto a=pose(.5f),b=pose(0);
  f.service->prepare(f.step,{a,b,1,{}});
  auto x=f.col<Vec3>({point(.8f)}),v=f.col<Vec3>({{}});
  auto d=f.buffer(nullptr,1,52),n=f.buffer(nullptr,1,28),u=f.buffer(nullptr,1,12);
  f.service->project(f.step,1,1,1,x.pages[0],v.pages[0],d.pages[0],n.pages[0],u.pages[0],
    [&](Page counter) {
      auto count=f.read<uint32_t>(counter);
      f.run();
      CHECK(*count==1);
      return *count;
    },{{},{},0,endpoint ? 0.f : .1f,endpoint ? .1f : 0.f});
  auto offset=f.read<float>(d.pages[0]);
  f.run();
  Vec3 at=point(.8f);
  for(int j=0;j<3;++j) at[j]+=offset[j];
  auto result=f.points(1,{at});
  f.run();
  CHECK(*result.d>=.99999f);
  CHECK(offset[0]*std::cos(tilt)-offset[2]*std::sin(tilt)<-.5f);
}
void deform(Device &device) {
  Fixture f(device);
  auto mesh = f.assets.insert(encode_shape({"MESH", 2, {0, 0, 0, 0, 6, 0, 0, 0, 6}}));
  f.init({{1, mesh, one, .1f}});
  auto p = f.pose({1}, {{-2, 0, 0}});
  std::vector<Deformation> samples{{1, .25f, f.col<Vec3>({{2, 0, 0}, {2, 6, 0}, {2, 0, 6}})},
                                   {1, 1, f.col<Vec3>({{0, 0, 0}, {0, 6, 0}, {0, 0, 6}})}};
  auto sweep = f.service->prepare(f.step, {p, p, 1, samples});
  auto steps = f.read<float>(sweep.travel);
  auto required = f.read<uint32_t>(sweep.required);
  auto a = f.points(.125f, {{-.8f, 1, 1}});
  auto b = f.points(.625f, {{-1.2f, 1, 1}});
  f.run();
  CHECK(*steps == 8 && required[0] == 1);
  CHECK(near(*a.d, .15f) && near(a.v[0][0], 8) && near(a.n[0][0], 1));
  CHECK(near(*b.d, .15f) && near(b.v[0][0], -8.f / 3) && near(b.n[0][0], -1));
}
// A rounded midpoint can be farther than half the segment from the
// near face of an offset mesh, even when the endpoint touches it.
void offsetEndpoint(Device &device) {
  Fixture f(device);
  constexpr float u=0x1p-23f, x=1+4*u;
  Shape tri{"MESH",2,{x,0,0, x,1,0, x,0,1}};
  f.init({{1,f.assets.insert(encode_shape(tri)),one,0}},{.26f,0,1024,1024,2});
  auto pose=f.pose({1},{{0,0,0}});
  f.service->prepare(f.step,{pose,pose,1,{}});
  auto links=f.col<Vec3>({{1+u,0,0},{x,0,0},{1+u,0,0},{1+2*u,0,0}});
  auto result=f.buffer(nullptr,2,4).pages[0];
  f.service->segments(f.step,.5f,links.pages[0],2,result);
  auto mask=f.read<uint32_t>(result);
  f.run();
  CHECK(mask[0]==1 && mask[1]==0);
}

// A plane offset from its pivot. Rounding the closest point from
// barycentric weights can make the triangle nearer than its own box.
// Compare the finite-radius query to the full scan on this device.
void offsetContact(Device &device) {
  Fixture f(device);
  Shape tri{"MESH",2,{-.53f,.33f,.59658223f, -.53f,.33f,-.08f, -.53f,.42f,-.08f}};
  f.init({{1,f.assets.insert(encode_shape(tri)),one,0}},{.0135f,0,1024,1024,2});
  auto pose=f.pose({1},{{0,0,0}});
  f.service->prepare(f.step,{pose,pose,1,{}});
  constexpr float radius=.0029702971f;
  std::vector<Vec3> p={{-.52702963f,.33017254f,.57955122f},{-.527f,.33017254f,.57955122f}};
  auto full=f.points(.5f,p);
  auto local=f.points(.5f,p,radius);
  f.run();
  for(int i=0;i<2;++i) {
    CHECK(full.id[i]==1);
    CHECK(local.id[i]==(full.d[i]<=radius ? 1u:0u));
    CHECK(local.d[i]==std::min(radius,full.d[i]));
  }
}

// Both ends miss this open triangle. The midpoint is exactly on it,
// while both edge-to-edge distance tests can round above zero.
void coplanarStencil(Device &device) {
  Fixture f(device);
  Shape tri{"MESH",2,{0,-1.f/64,-18.f/64, 0,1.f/64,-15.f/64, 0,-1.f/64,-14.f/64}};
  f.init({{1,f.assets.insert(encode_shape(tri)),one,0}});
  auto pose=f.pose({1},{{0,0,0}});
  f.service->prepare(f.step,{pose,pose,1,{}});
  auto dist=f.points(1,{{0,0,-.5f},{0,0,-.25f},{0,0,0}});
  auto marker=f.col<float>({0,0,-.5f,1,0,0,0,0});
  auto result=f.buffer(nullptr,1,4).pages[0];
  f.service->stencils(f.step,1,1,marker.pages[0],1,result);
  auto mask=f.read<uint32_t>(result);
  f.run();
  CHECK(dist.d[0]>0 && dist.d[1]==0 && dist.d[2]>0);
  CHECK(*mask & (1u<<28));
}

Plan panelPlan(Limits caps,int width,int height,int copies=1) {
  Assets assets;
  std::vector<Solid> shards;
  for(int i=0;i<copies;++i) {
    Shape mesh{"MESH",2,{}};
    for(int y=0;y<height;++y) for(int x=0;x<width;++x)
      for(int k:{0,1,3,0,3,2})
        mesh.data.insert(mesh.data.end(),{(x+(k&1))/64.f,(y+(k>>1))/64.f,(i+1)/1024.f});
    shards.push_back({Id(i+1),assets.insert(encode_shape(mesh)),one,0});
  }
  return colliders(assets,shards,{1},caps)->plan();
}
// The SDF exactly fits a 128 MiB binding. Cloth drains staging
// between parameter blocks, so only a single upload must fit at once.
void clothStaging(Limits caps) {
  caps.binding_bytes=128u<<20;
  caps.alignment=256;
  Assets assets;
  Shape panel{"MESH",2,{}};
  // 64 by 32 quads spanning 256 by 192 eight-cell bricks.
  for(int y=0;y<32;++y) for(int x=0;x<64;++x)
    for(int k:{0,1,3,0,3,2})
      panel.data.insert(panel.data.end(),{(x+(k&1))*(2044.f/64),(y+(k>>1))*(1532.f/32),1.f});
  auto shape=assets.insert(encode_shape(panel));
  auto service=colliders(assets,{{1,shape,one,0}},{1,16384,0,0,3},caps);
  CHECK(service->local_tiles()==49152+16384);
  auto uploads=service->uploads(0);
  CHECK(uploads.bake>caps.binding_bytes);
  CHECK(uploads.largest==49152*16);
}

void shardCapacity(Limits caps) {
  // 1,000 distinct 800-facet panels. No sharing by asset hash.
  caps.binding_bytes=128u<<20;
  auto plan=panelPlan(caps,20,20,1000);
  uint64_t geometry=0,index=0;
  for(auto &a:plan) {
    if(a.name=="colliders/geometry") geometry=a.capacity*a.stride;
    if(a.name=="colliders/bricks") index=a.capacity*a.stride;
  }
  constexpr uint64_t budget=32u<<20;
  CHECK(geometry>=1000*800*36 && geometry<=budget);
  CHECK(index>1000*16 && index<=8192*16+Colliders::facet_bytes(budget/36));
}
void facetBinding(Limits caps) {
  // A compact panel fits in one brick. Only the 192-facet panel
  // should also allocate a search tree.
  for(int h:{7,8}) for(auto &a:panelPlan(caps,12,h))
    if(a.name=="colliders/bricks") CHECK((a.capacity>1)==(h==8));
  // Scaled analogue of 3M facets under a 128 MiB binding limit.
  caps.binding_bytes=65536;
  auto plan=panelPlan(caps,32,24);
  for(auto &a:plan) CHECK(a.capacity*a.stride<=caps.binding_bytes);
}

// Deformation can part a welded seam. The midpoint then has odd
// parity even when the link passes between facets without a hit.
void deformedStencil(Device &device) {
  Fixture f(device);
  Shape tetra{"MESH",2,{}};
  Vec3 a{.1f,-1,-.375f}, b{.1f,1,-.375f}, c{.1f,0,1}, d{-1,0,0};
  std::vector<Vec3> points{a,b,c,a,d,b,b,d,c,c,d,a};
  for(auto p:points) tetra.data.insert(tetra.data.end(),p.begin(),p.end());
  f.init({{1,f.assets.insert(encode_shape(tetra)),one,0}});
  for(size_t i=3;i<points.size();++i) points[i][0]-=2;
  auto pose=f.pose({1},{{0,0,0}});
  std::vector<Deformation> samples{{1,1,f.col(points)}};
  f.service->prepare(f.step,{pose,pose,1,samples});
  auto dist=f.points(1,{{0,0,-.5f},{0,0,-.25f}});
  auto marker=f.col<float>({0,0,-.5f,1,0,0,0,0});
  auto result=f.buffer(nullptr,1,4).pages[0];
  f.service->stencils(f.step,1,1,marker.pages[0],1,result);
  auto mask=f.read<uint32_t>(result);
  f.run();
  CHECK(dist.d[0]>0 && dist.d[1]<0);
  CHECK(*mask & (1u<<28));  // unshifted lattice, upper Z neighbour
}
void distantOverlap(Device &device) {
  Fixture f(device);
  auto thin = f.assets.insert(encode_shape({"BOX", 2, {.005f, .02f, .02f}}));
  auto wide = f.assets.insert(encode_shape({"BOX", 2, {.171514064f, .02f, .02f}}));
  f.init({{1, thin, one, 0}, {2, wide, one, 0}}, {.01f, 16, 1024, 1024, 128, 24, 4});
  Vec3 x{478705.96875f, 0, 0};
  auto a = f.pose({1, 2}, {x, {478705.8125f, 0, 0}});
  f.service->prepare(f.step, {a, a, 1, {}});
  auto h = f.points(.5f, {x});
  f.run();
  CHECK(*h.id == 2 && near(*h.d, -.015264064f));
}
void hierarchy(Device &device) {
  Fixture f(device);
  auto box = f.assets.insert(encode_shape({"BOX", 2, {1, 1, 1}}));
  auto cylinder = f.assets.insert(encode_shape({"CYLINDER", 0, {1, 3}}));
  auto sphere = f.assets.insert(encode_shape({"SPHERE", 2, {.5f}}));
  f.init({{11, box, one, 0},
          {2, cylinder, one, 0},
          {5, sphere, one, 0},
          {8, sphere, one, 0},
          {7, box, one, 0}});
  auto a = f.pose({2, 5, 7, 11}, {{20, 0, 0}, {0, 0, 0}, {-20, 0, 0}, {-40, 0, 0}});
  auto b = a;
  b.pieces.columns["scale"] = f.col<Vec3>({one, one, {2, 1, 1}, one});
  b.knots = {2,
             {{"id", f.col<Id>({5, 5})},
              {"P", f.col<Vec3>({{0, 0, -6}, {0, 0, 3}})},
              {"frac", f.col<float>({.25f, .5f})},
              {"orient", f.col<Quat>({identity, identity})}}};
  auto sweep = f.service->prepare(f.step, {a, b, 1, {}});
  auto steps = f.read<float>(sweep.travel);
  auto h = f.points(.375f, {{23.5f, 0, 0}, {0, 0, -.5f}, {-18, 0, 0}, {-40, 0, 0}});
  f.run();
  CHECK(*steps == 36);
  CHECK(h.id[0] == 2 && near(h.d[0], .5f) && near(h.n[0][0], 1));
  CHECK(h.id[1] == 5 && near(h.d[1], .5f) && near(h.v[1][2], 36));
  CHECK(h.id[2] == 7 && near(h.d[2], .625f) && near(h.v[2][0], 1));
  CHECK(h.id[3] == 11 && near(h.d[3], -1));
  Poses empty{};
  f.service->prepare(f.step, {empty, empty, 0, {}});
  auto miss = f.points(1, {{0, 0, 0}});
  f.run();
  CHECK(*miss.d == std::numeric_limits<float>::max() && !*miss.id && *miss.v == Vec3{} &&
        *miss.n == Vec3{});
}
void closed(Device &device) {
  Fixture f(device);
  auto hull = f.assets.insert(encode_shape({"CONVEX_HULL", 2, {0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3}}));
  f.init({{1, hull, one, 0}, {2, hull, one, 0}});
  auto a = f.pose({1, 2}, {{0, 0, 0}, {5, 0, 0}});
  auto sweep = f.service->prepare(f.step, {a, a, 0, {}});
  auto required = f.read<uint32_t>(sweep.required);
  auto h = f.points(.5f, {{.1f, .3f, .5f}, {4.8f, .3f, .5f}});
  f.run();
  CHECK(required[0] == 1);
  CHECK(h.id[0] == 1 && near(h.d[0], -.1f) && near(h.n[0][0], -1) && h.v[0] == Vec3{});
  CHECK(h.id[1] == 2 && near(h.d[1], .2f));
  // Resize can flatten a hull onto a plane between two cell centres.
  auto flat = f.pose({1, 2}, {{.625f, 0, 0}, {5, 0, 0}});
  flat.pieces.columns["scale"] = f.col<Vec3>({{0,1,1}, one});
  f.service->prepare(f.step, {a, flat, 1, {}});
  auto sheet = f.faces(1);
  f.run();
  CHECK(sheet.first[face_slots + negative_face(0, cell(1,1,1))] == 1);
  CHECK(sheet.first[face_slots + negative_face(0, cell(1,3,3))] == 0);
}
void compound(Device &device) {
  Fixture f(device);
  auto box = f.assets.insert(encode_shape({"BOX", 2, {1, .5f, .5f}}));
  auto group = [&](Hash h, Vec3 p, Quat q, float margin) {
    Shape shape{"COMPOUND"};
    shape.children.push_back({h, p, q, one, margin});
    return f.assets.insert(encode_shape(shape));
  };
  auto nested = group(group(box, {2, 0, 0}, identity, .25f), {1, 0, 0}, {0, 0, .708f, .708f}, 0);
  auto tri = f.assets.insert(encode_shape({"MESH", 2, {0, 0, 0, 0, 5, 0, 0, 0, 5}}));
  auto padded = group(tri, {0, 0, 0}, identity, .25f);
  auto tetra = f.assets.insert(
      encode_shape({"MESH", 2, {0, 0, 0, 0, 10, 0,  10, 0,  0, 0,  0, 0, 10, 0,  0, 0, 0, 10,
                                0, 0, 0, 0, 0,  10, 0,  10, 0, 10, 0, 0, 0,  10, 0, 0, 0, 10}}));
  auto closedChild = group(tetra, {0, 0, 0}, identity, .25f);
  f.init({{1, nested, {.5f,.5f,.5f}, 0}, {2, padded, one, 0}, {3, closedChild, one, 0}});
  CHECK(f.service->radius(0,{})>=3.25f);
  auto shell=colliders(f.assets,{{1,tri,one,.5f}},{1,0,1,1,1},device.limits());
  shell->track({{1,{one,one}}});
  CHECK(shell->radius(0,{})>=std::sqrt(50.f)+.25f);
  auto p = f.pose({1, 2, 3}, {{0, 0, 0}, {30, 0, 0}, {50, 0, 0}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto h = f.points(.5f, {{1, 3.5f, 0}, {20, 1, 1}, {51, 1, 1}});
  f.run();
  CHECK(near(*h.d, .25f) && near(h.n[0][1], 1));
  CHECK(h.id[1] == 2 && near(h.d[1], 9.75f));
  CHECK(h.id[2] == 3 && near(h.d[2], -1.25f));
}
void paddle(Device &device) {
  Fixture f(device);
  auto mesh=f.assets.insert(encode_shape({"MESH",2,{0,0,0, 0,1,0, 4,0,0}}));
  auto dry=f.assets.insert(encode_shape({"EMPTY",2,{}}));
  f.init({{2,dry,one,0,false,true},{1,mesh,{2,1,1},0}});
  CHECK(f.service->receivers()==std::vector<Id>({1,2}));
  CHECK(f.service->radius(1,{1,2,3})==0);
  smoke::Feedback feedback;
  feedback.local_center=[](Id) { return Vec3{-.5f,0,0}; };
  feedback.mobility=[](Id) {
    liquid::Mobility body{};
    body.inverseMass=1;
    body.radius=.25f; // only the BASE hull
    body.angular[2]=1;
    return body;
  };
  auto body=liquid::receiver(*f.service,feedback,0);
  CHECK(body.radius>=9 && body.radius<9.1f && body.followsDrift());
  auto partner=liquid::receiver(*f.service,feedback,1);
  CHECK(partner.inverseMass==1 && !partner.followsDrift());
  auto extended=f.assets.insert(encode_shape({"MESH",2,{0,0,0, 0,1,0, 5,0,0}}));
  f.service->track({{1,{{3,1,1},one,mesh,extended}}});
  body=liquid::receiver(*f.service,feedback,0);
  CHECK(body.radius>=16.5f && body.radius<16.6f);
}

void diagonal(Device &device) {
  Fixture f(device);
  auto mesh=f.assets.insert(encode_shape({"MESH",2,{0,0,0, 160,0,160, 0,160,160}}));
  f.init({{1,mesh,one,0}}, {1,0,1,1,1});
  auto p=f.pose({1},{{0,0,0}});
  auto sweep=f.service->prepare(f.step,{p,p,1,{}});
  auto required=f.read<uint32_t>(sweep.required);
  f.run();
  auto capacity=f.views.at("colliders/bricks").capacity;
  std::cout<<"diagonal bricks "<<required[0]<<"/"<<capacity<<std::endl;
  CHECK(required[0]==capacity && capacity>=210 && capacity<1000);
  auto reserve=colliders(f.assets,{{1,mesh,one,0}}, {1,8192,1,1,1},device.limits());
  for(auto &a:reserve->plan()) if(a.name=="colliders/bricks") CHECK(a.capacity==capacity+8192);
}

void overflow(Device &device) {
  Fixture f(device);
  auto mesh = f.assets.insert(encode_shape({"MESH", 2, {0, 0, 0, 100, 0, 100, 0, 100, 100}}));
  // Reject before any buffer is allocated, including a span of
  // hundreds of millions of tiles along a single thin strip.
  auto limits=device.limits();
  limits.binding_bytes=16*2048;
  try {
    colliders(f.assets,{{1,mesh,one,.01f}},{.01f,0,1,1,1},limits);
    CHECK(false);
  } catch(const Error &e) {
    CHECK(std::string(e.what()).find("Local mesh exceeds")!=std::string::npos);
  }
}
void strips(Device &device) {
  Fixture f(device);
  auto mesh = f.assets.insert(encode_shape(
      {"MESH", 2, {0, 0, 0, 100, 0, 0, 0, 0, 1e-7f, 0, 1e-6f, 0, 100, 1e-6f, 0, 0, 1e-6f, 1e-7f}}));
  // Reject before any buffer is allocated, including a span of
  // hundreds of millions of tiles along a single thin strip.
  auto limits=device.limits();
  limits.binding_bytes=16*2048;
  try {
    colliders(f.assets,{{1,mesh,one,.01f}},{1e-7f,0,1,1,1},limits);
    CHECK(false);
  } catch(const Error &e) {
    CHECK(std::string(e.what()).find("Local mesh exceeds")!=std::string::npos);
  }
}
void growth(Device &device) {
  // Force three pages and a partial tail without a production-size allocation.
  Array mac{"grid/mac", 9, 6912, STATE};
  mac.page_bytes = 4 * mac.stride;
  mac.initial = 1;
  world::Storage arena(device, {mac}, 0);
  auto previous = arena.views(0, 0), next = arena.views(0, 1);
  auto resident = estimate(device, {mac}, 0).device;
  auto old = next.at(mac.name).pages.front().buffer;
  try {
    arena.reserve(next, "grid", 9, resident, resident);
    CHECK(false);
  } catch (const Error& e) {
    CHECK(e.code == "world.device_budget" && e.bytes > resident);
  }
  CHECK(next.at(mac.name).pages.front().buffer == old);
  arena.reserve(next, "grid", 9, resident, device.limits().budget);
  auto& grown = next.at(mac.name);
  CHECK(grown.capacity == 9 && grown.pages.size() == 3 && grown.pages[2].bytes == mac.stride);
  CHECK(arena.views(0, 0).at(mac.name).pages.front().buffer == previous.at(mac.name).pages.front().buffer);
}
void adjacentBoxes(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{1,1,1}}));
  f.init({{1,box,one,0},{2,box,one,0}});
  // The X link spans [-1,0]. One box covers the last .3 of it.
  // The Y wall ends just outside the face but is nearer to the
  // outermost row of patch centres. It must not mask the X box.
  auto p=f.pose({1,2},{{.7f,3,3},{-.5f,4.505f,3}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  CHECK(near(result.first[face_slots+negative_face(0,cell(0,3,3))],.3f));
}
void compactBox(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{.1f,.1f,.1f}}));
  f.init({{1,box,one,0}});
  auto p=f.pose({1},{{0,3,3}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  // No quadrature ray hits the box. The volume on either side of
  // the central node is half of .2 cubed, on each MAC axis.
  for(int axis=0;axis<3;axis++) for(int side=0;side<=1;side++) {
    auto link=negative_face(axis,cell(axis==0 ? side:0,3+(axis==1 ? side:0),3+(axis==2 ? side:0)));
    CHECK(near(result.first[face_slots+link],.004f));
  }
}
void sheetBehindBox(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{.02f,.02f,.02f}}));
  auto plate=f.assets.insert(encode_shape({"BOX",2,{.02f,1,1}}));
  f.init({{1,box,one,0},{2,plate,one,0}});
  // Both pressure nodes are exterior. The small box clips one
  // patch but the plate still seals the entire remainder.
  auto p=f.pose({1,2},{{.5f,3.43f,3.375f},{.8f,3,3}});
  auto q=f.pose({1,2},{{.5f,3.43f,3.375f},{.8f,3,3}});
  p.pieces.columns["scale"]=f.col<Vec3>({one,{.9f,1,1}});
  q.pieces.columns["scale"]=f.col<Vec3>({one,{1.1f,1,1}});
  f.service->prepare(f.step,{p,q,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(result.first[link]==1);
  // The plate expands about its centre. Only the compact
  // box's volume is stationary, even in the partially covered patch.
  CHECK(near(result.second[link],-.2f*.02f*(1-.04f*.04f*.04f)));
}
void grazingSheet(Device &device) {
  Fixture f(device);
  auto mesh=f.assets.insert(encode_shape({"MESH",2,{
      -100,-.01f,.00001f, 100,.01f,.00001f, 0,0,10}}));
  f.init({{1,mesh,one,.000022f}});
  // The midpoint of a single offset ray lies inside the padded edge.
  // The segment endpoints and its plane crossing miss the triangle.
  auto p=f.pose({1},{{.5f,3.375f,3.375f}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  CHECK(near(result.first[face_slots+negative_face(0,cell(1,3,3))],1.f/16));
}
void foldedSheet(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{.02f,.02f,.02f}}));
  // The near flap is above all sixteen rays. Only the triangle at
  // local x=.3 crosses them and it moves as the mesh stretches.
  auto mesh=f.assets.insert(encode_shape({"MESH",2,{
      0,.5f,-1, 0,.5f,1, 0,1,0,
      .3f,-2,-2, .3f,3,-2, .3f,-2,3}}));
  f.init({{1,box,one,0},{2,mesh,one,.02f}});
  auto p=f.pose({1,2},{{.5f,3.43f,3.375f},{.5f,3,3}});
  auto q=f.pose({1,2},{{.5f,3.43f,3.375f},{.5f,3,3}});
  p.pieces.columns["scale"]=f.col<Vec3>({one,{.9f,1,1}});
  q.pieces.columns["scale"]=f.col<Vec3>({one,{1.1f,1,1}});
  f.service->prepare(f.step,{p,q,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(result.first[link]==1);
  CHECK(near(result.second[link],.2f*.3f*(1-.04f*.04f*.04f)));
}
void roundedBoxCorner(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{.06f,.06f,.06f}}));
  Shape shape{"COMPOUND"};
  shape.children.push_back({box,{0,0,0},identity,one,.042f});
  f.init({{1,f.assets.insert(encode_shape(shape)),one,0}});
  // The closest corner of the x link misses by sqrt(2)*.03 - .042.
  // Moving the box inward by .01 brings that radius into the link.
  for(float y:{3.59f,3.58f}) {
    auto p=f.pose({1},{{1.09f,y,3.375f}});
    f.service->prepare(f.step,{p,p,1,{}});
    auto result=f.faces(.5f,-1,true);
    f.run();
    auto value=result.first[face_slots+negative_face(0,cell(1,3,3))];
    CHECK(y==3.59f ? value==0 : value>0);
  }
}
void translatingPlate(Device &device) {
  Fixture f(device);
  auto shape=f.assets.insert(encode_shape({"BOX",2,{.08f,2,2}}));
  f.init({{1,shape,one,0}});
  // In one second the plate moves (1,-1,0) along its diagonal.
  // Every covered x link must carry unit velocity, irrespective
  // of its blocked fraction, for uniform co-flow to be solenoidal.
  auto a=f.pose({1},{{-1,3.5f,3}});
  auto b=f.pose({1},{{0,2.5f,3}});
  for(auto p:{&a,&b})
    p->pieces.columns["orient"]=f.col<Quat>({{0,0,std::sin(.39269908f),std::cos(.39269908f)}});
  f.service->prepare(f.step,{a,b,1,{}});
  auto [frac,v]=f.faces(.5f,-1,true);
  f.run();
  auto index=face_slots+negative_face(0,cell(0,3,3));
  CHECK(frac[index]>0 && near(v[index],1));

  // Reuse the same cuts under a new trial translation. Exercise both
  // a complete directory and exhaustion after a single cached face.
  for(uint32_t capacity:{1u,3456u}) {
    auto [cover,speed]=f.faces(.5f,-1,true,capacity);
    f.run();
    for(unsigned j=0;j<2*face_slots;++j) CHECK(cover[j]==frac[j]);
    CHECK(near(speed[index],3));
  }

  // At 45 degrees half the offset rays miss a sheet passing through
  // the pressure node. Both X and Y links must isolate the buried node.
  auto center=f.pose({1},{{0,3,3}});
  center.pieces.columns["orient"]=a.pieces.columns["orient"];
  f.service->prepare(f.step,{center,center,1,{}});
  auto sealed=f.faces(.5f,-1,true);
  f.run();
  for(int axis=0;axis<2;axis++) for(int side=0;side<=1;side++) {
    auto link=negative_face(axis,cell(axis==0 ? side:0,3+(axis==1 ? side:0),3));
    CHECK(sealed.first[face_slots+link]==1);
  }
}
void touchingWalls(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{1,2,2}}));
  f.init({{1,box,one,0},{2,box,one,0}});
  // Both endpoints are buried. The two opposing half links meet at
  // x=.5. Each contributes its own share of the normal flux.
  auto p=f.pose({1,2},{{-.5f,3,3},{1,3,3}});
  auto q=f.pose({1,2},{{-.5f,3,3},{2,3,3}});
  f.service->prepare(f.step,{p,q,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(result.first[link]==1);
  CHECK(near(result.second[link],.5f));
}
void touchingShapes(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{1,2,2}}));
  f.init({{1,box,one,0},{2,box,one,0}});
  auto p=f.pose({1,2},{{-.5f,3,3},{2,3,3}});
  auto q=f.pose({1,2},{{-.5f,3,3},{2,3,3}});
  q.pieces.columns["scale"]=f.col<Vec3>({one,{2,1,1}});
  f.service->prepare(f.step,{p,q,1,{}});
  auto moving=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(near(moving.first[link],1));
  CHECK(near(moving.second[link],-.5f));

  // A third box wins the closest-point query near its corner.
  // The two facing boxes still fill the entire dual cell.
  Fixture triple(device);
  auto wall=triple.assets.insert(encode_shape({"BOX",2,{1,2,2}}));
  auto corner=triple.assets.insert(encode_shape({"BOX",2,{2,2,2}}));
  triple.init({{1,wall,one,0},{2,wall,one,0},{3,corner,one,0}});
  auto pose=triple.pose({1,2,3},{{-.5f,3,3},{1.5f,3,3},{-1.45f,1.175f,1.175f}});
  triple.service->prepare(triple.step,{pose,pose,1,{}});
  auto covered=triple.faces(.5f,-1,true);
  triple.run();
  CHECK(covered.first[link]==1);

  // At the outer sample the corner of the left box is missing.
  // The third box fills this corner and reaches the right wall.
  Fixture fill(device);
  auto left=fill.assets.insert(encode_shape({"BOX",2,{1.1875f,1.203125f,2}}));
  auto right=fill.assets.insert(encode_shape({"BOX",2,{1.3125f,2,2}}));
  auto top=fill.assets.insert(encode_shape({"BOX",2,{1.40625f,1.390625f,2}}));
  fill.init({{1,left,one,0},{2,right,one,0},{3,top,one,0}});
  auto shapes=fill.pose({1,2,3},{{-.8125f,2.203125f,3},{1.6875f,3,3},{-.59375f,4.609375f,3}});
  fill.service->prepare(fill.step,{shapes,shapes,1,{}});
  auto solid=fill.faces(.5f,-1,true);
  fill.run();
  CHECK(solid.first[link]==1);

  // The overlap lies entirely on the flat face of a rounded box.
  Fixture rounded(device);
  auto cube=rounded.assets.insert(encode_shape({"BOX",2,{1.25f,1.25f,2}}));
  auto side=rounded.assets.insert(encode_shape({"BOX",2,{1.25f,2,2}}));
  Shape group{"COMPOUND"};
  group.children.push_back({cube,{0,0,0},identity,one,1.f/64});
  auto padded=rounded.assets.insert(encode_shape(group));
  rounded.init({{1,cube,one,0},{2,side,one,0},{3,padded,one,0}});
  auto walls=rounded.pose({1,2,3},{{-.8125f,2.1875f,3},{1.6875f,3,3},{-.640625f,4.484375f,3}});
  rounded.service->prepare(rounded.step,{walls,walls,1,{}});
  auto joined=rounded.faces(.5f,-1,true);
  rounded.run();
  CHECK(joined.first[link]==1);

  // A tangent plane through the corner sphere would close this
  // sample, but the curved surface leaves space under the wall.
  Fixture curved(device);
  auto small=curved.assets.insert(encode_shape({"SPHERE",2,{.71f}}));
  auto large=curved.assets.insert(encode_shape({"SPHERE",2,{1.f}}));
  auto slab=curved.assets.insert(encode_shape({"BOX",2,{1,2,2}}));
  curved.init({{1,small,one,0},{2,slab,one,0},{3,large,one,0}});
  auto scene=curved.pose({1,2,3},{{-.2f,3,3},{1.5f,3,3},{-.4999f,3.375f,3.375f}});
  curved.service->prepare(curved.step,{scene,scene,1,{}});
  auto open=curved.faces(.5f,-1,true);
  curved.run();
  CHECK(open.first[link]<1);

  // Tangency at the centre leaves real fluid around the contact.
  Fixture g(device);
  auto ball=g.assets.insert(encode_shape({"SPHERE",2,{1.5f}}));
  g.init({{1,ball,one,0},{2,ball,one,0}});
  auto a=g.pose({1,2},{{-1,3,3},{2,3,3}});
  g.service->prepare(g.step,{a,a,1,{}});
  auto tangent=g.faces(.5f,-1,true);
  g.run();
  CHECK(tangent.first[link]>.5f && tangent.first[link]<1);
}
// At the scale reversal the two skins coincide. The sheet seals a
// link lying in its plane, with zero mean velocity from the reversal.
void collapsedScale(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{2,2,2}}));
  f.init({{1,box,one,0}});
  auto p=f.pose({1},{{0,3,3}});
  auto q=p;
  p.pieces.columns["scale"]=f.col<Vec3>({one});
  q.pieces.columns["scale"]=f.col<Vec3>({{1,-1,1}});
  f.service->prepare(f.step,{p,q,1,{}});
  auto [area,speed]=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(area[link]==1);
  CHECK(near(speed[link],0));
}
// Both walls have the same affine velocity at every position.
// Overlap changes the area split but not the mean face speed.
void pairedScale(Device &device) {
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{2,2,2}}));
  f.init({{1,box,one,0},{2,box,one,0}});
  const float angle=-.38f;
  float c=std::cos(angle),s=std::sin(angle);
  auto p=f.pose({1,2},{{-1.3f*c,3-1.3f*s,3},{2.3f*c,3+2.3f*s,3}});
  Quat rot={0,0,std::sin(angle/2),std::cos(angle/2)};
  p.pieces.columns["orient"]=f.col<Quat>({rot,rot});
  auto q=p;
  p.pieces.columns["scale"]=f.col<Vec3>({{1,.875f,1},{1,.875f,1}});
  q.pieces.columns["scale"]=f.col<Vec3>({{1,1.125f,1},{1,1.125f,1}});
  f.service->prepare(f.step,{p,q,1,{}});
  auto [area,speed]=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(area[link]==1 && near(speed[link],.125f*s*s));
}
void buriedLink(Device &device,bool tangent) {
  // One end lies 0.05 cells inside a sloping wall. The next
  // control cell is entirely buried, even though the dual volume
  // has a wet corner. There can be no flux into that cell.
  Fixture f(device);
  auto box=f.assets.insert(encode_shape({"BOX",2,{2,2,2}}));
  f.init({{1,box,one,0}});
  const float angle=-.38f;
  auto p=f.pose({1},{{1.95f*std::cos(angle),3+1.95f*std::sin(angle),3}});
  p.pieces.columns["orient"]=f.col<Quat>({{0,0,std::sin(angle/2),std::cos(angle/2)}});
  // At the midpoint the same box is growing along local X or Y.
  // The buried link must carry that face speed on the whole patch.
  auto q=p;
  Vec3 start=one,end=one;
  start[tangent]=.875f;
  end[tangent]=1.125f;
  p.pieces.columns["scale"]=f.col<Vec3>({start});
  q.pieces.columns["scale"]=f.col<Vec3>({end});
  f.service->prepare(f.step,{p,q,1,{}});
  auto [area,speed]=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(area[link]==1);
  CHECK(area[face_slots+negative_face(0,cell(0,3,3))]<1);
  // Tangential scale acts at the link centre, half a cell from the
  // reference endpoint along X, projected onto local Y and back.
  float expected=tangent ? .125f*std::sin(angle)*std::sin(angle) : -.5f*std::cos(angle);
  CHECK(near(speed[link],expected));
  // The same split is reused during pressure trials. Both portions
  // keep their deformation and gain the trial's 2 m/s translation.
  auto cached=f.faces(.5f,-1,true,2*face_slots);
  f.run();
  CHECK(cached.first[link]==1 && near(cached.second[link],2+expected));
}
void sharedEdge(Device &device) {
  // The same x-z section at y=3. A short overlap leaves paths
  // around both ends of an otherwise separating edge.
  for(float shift:{0.f,1.4f}) {
    Fixture f(device);
    auto box=f.assets.insert(encode_shape({"BOX",2,{2,1.6f,2}}));
    f.init({{1,box,one,0},{2,box,one,0}});
    auto p=f.pose({1,2},{{-1.5f,3-shift,1},{2.5f,3+shift,5}});
    f.service->prepare(f.step,{p,p,1,{}});
    auto result=f.faces(.5f,-1,true);
    f.run();
    float area=result.first[face_slots+negative_face(0,cell(1,3,3))];
    CHECK(shift==0 ? area==1 : (area>0 && area<1));
  }
}
void pipeFlow(Device &device,bool joint,float diameter=1.3f,float align=3.5f) {
  Fixture f(device);
  Shape shape{"MESH",2,{}};
  constexpr int sides=24;
  // Two overlapping sections have a seam across the axial links.
  // Their end caps do not obstruct the bore.
  auto section=[&](float start,float end) {
    auto vertex=[&](int ring,int i) {
      float a=6.28318531f*(i%sides)/sides;
      float r=.5f*diameter+(ring<2 ? .55f:0.f);
      shape.data.insert(shape.data.end(),{(ring==1 || ring==2) ? end:start,r*std::cos(a),r*std::sin(a)});
    };
    for(int i=0;i<sides;++i) for(int j=0;j<4;++j) {
      int k=(j+1)%4;
      vertex(j,i); vertex(j,i+1); vertex(k,i+1);
      vertex(j,i); vertex(k,i+1); vertex(k,i);
    }
  };
  if(joint) {
    section(-3,.1f);
    section(-.1f,3);
  } else section(-3,3);
  f.init({{1,f.assets.insert(encode_shape(shape)),one,0}});
  if(joint && align==3) {
    // At 51 degrees the central ray crosses a side wall, but
    // almost half of the face still carries the bore around it.
    constexpr float angle=.89011792f;
    auto p=f.pose({1},{{2+.2f*std::cos(angle),2.4f+.2f*std::sin(angle),3}});
    p.pieces.columns["orient"]=f.col<Quat>({{0,0,std::sin(.5f*angle),std::cos(.5f*angle)}});
    f.service->prepare(f.step,{p,p,1,{}});
    auto result=f.faces(.5f,-1,true);
    f.run();
    CHECK(result.first[face_slots+negative_face(0,cell(2,3,3))]<.6f);
  }
  for(float angle:{0.f,.523598776f}) for(float speed:{0.f,.25f}) {
    auto pose=[&](float t) {
      auto p=f.pose({1},{{.5f+t*speed,align,align}});
      p.pieces.columns["orient"]=f.col<Quat>({{0,0,std::sin(.5f*angle),std::cos(.5f*angle)}});
      return p;
    };
    auto a=pose(-.5f),b=pose(.5f);
    f.service->prepare(f.step,{a,b,1,{}});
    auto result=f.faces(.5f,-1,true);
    f.run();
    if(align==3) {
      // At the tilted joint one endpoint overlaps both sections.
      // The first end cap and the next inner face are different walls.
      if(angle!=0) CHECK(result.first[face_slots+negative_face(0,cell(1,4,3))]<1);
      continue;
    }
    // At zero tilt the four pressure columns sit inside the wall.
    // Even at 30 degrees the open bore carries more than one grid
    // face of axial flow at unit speed relative to the wall.
    float open=0;
    for(int y:{3,4}) for(int z:{3,4}) {
      auto link=face_slots+negative_face(0,cell(1,y,z));
      CHECK(result.first[link]>0 && result.first[link]<1);
      CHECK(near(result.second[link],speed));
      open+=1-result.first[link];
    }
    CHECK(open*std::cos(angle)>1);
  }
}

// Solidify around an open vessel produces one closed mesh. The base
// separates liquid on either side even when the vessel spans many cells.
void vessel(Device &device) {
  enum Foot { absent,beside,across };
  auto vesselCase=[&](bool bowl,float thickness,bool reverse=false,Foot foot=absent) {
    Fixture f(device);
    Shape shape{"MESH",2,{}};
    constexpr int sides=12;
    auto vertex=[&](int ring,int i) {
      float angle=6.28318531f*(i%sides)/sides;
      float x=ring==0 ? -.5f*thickness:ring==3 ? .5f*thickness:5.f;
      float r=3.f+(bowl && (ring==1 || ring==2) ? 2.f:0.f)-(ring>=2 ? thickness:0);
      shape.data.insert(shape.data.end(),{x,r*std::cos(angle),r*std::sin(angle)});
    };
    for(int i=0;i<sides;++i) {
      for(int j=0;j<3;++j) {
        vertex(j,i); vertex(j,i+1); vertex(j+1,i+1);
        vertex(j,i); vertex(j+1,i+1); vertex(j+1,i);
      }
      if(i>0 && i+1<sides) {
        vertex(0,0); vertex(0,i+1); vertex(0,i);
        vertex(3,0); vertex(3,reverse ? i+1:i); vertex(3,reverse ? i:i+1);
      }
    }
    if(foot!=absent) {
      // Place a closer foot either beside the sample rays or across
      // them. In both cases only the base separates the endpoints.
      int quads[][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
      for(auto &q:quads) for(int j:{0,1,2,0,2,3})
        if(foot==across)
          shape.data.insert(shape.data.end(),{(q[j]&4) ? -.59375f:-3.f,
                                               (q[j]&2) ? 2.f:-2.f,(q[j]&1) ? 2.f:-2.f});
        else shape.data.insert(shape.data.end(),{(q[j]&4) ? -.21f:-2.5f,
                                             (q[j]&2) ? 2.65f:.41f,(q[j]&1) ? 1.2f:-1.2f});
    }
    f.init({{1,f.assets.insert(encode_shape(shape)),one,0}});
    if(!bowl && thickness==.5f) {
      // The inner floor ends at x=1. The pressure node at the
      // corner is buried laterally, with a path out below it.
      auto p=f.pose({1},{{.75f,.5f,2.5f}});
      f.service->prepare(f.step,{p,p,1,{}});
      auto result=f.faces(.5f,-1,true);
      f.run();
      CHECK(result.first[face_slots+negative_face(0,cell(1,3,3))]==1);
    }
    auto testLink=[&](float x,float tilt,float speed,int last=1,bool diagonal=false) {
      auto pose=[&](float t) {
        auto p=f.pose({1},{{x+t*speed,3,3}});
        float sine=std::sin(.5f*tilt);
        float v=diagonal ? sine/std::sqrt(2.f):0.f;
        p.pieces.columns["orient"]=f.col<Quat>({{0,-v,diagonal ? v:sine,std::cos(.5f*tilt)}});
        return p;
      };
      auto a=pose(-.5f),b=pose(.5f);
      f.service->prepare(f.step,{a,b,1,{}});
      auto result=f.faces(.5f,-1,true);
      f.run();
      bool sealed=false;
      for(int r=1;r<=last;++r) {
        auto link=face_slots+negative_face(0,cell(r,3,3));
        if(result.first[link]==1) {
          CHECK(near(result.second[link],speed));
          sealed=true;
        }
      }
      CHECK(sealed);
    };
    // The wall contains one pressure node, or two at a steep
    // angle. No chain of partial openings may join the fluid sides.
    if(!bowl && !reverse && foot==absent) {
      if(thickness==.4f) {
        testLink(1,0,0,2);
        testLink(.9f,-std::atan(.5f),.25f,2);
        // Same sweep with slope .6 along each transverse axis.
        testLink(.9f,-std::atan(.6f*std::sqrt(2.f)),.25f,2,true);
      }
      if(thickness==.9f) testLink(1.5f,-std::atan(1.f),.25f,3);
    }
    if(!bowl && !reverse && foot==absent && thickness==.1f) {
      // Both pressure points are in fluid, separated by the base,
      // though some outer quadrature rays miss it entirely.
      testLink(.9f,-std::atan(.6f),0);
      testLink(.1f,std::atan(.6f),.25f);
    }
    if(foot==across) testLink(.96875f,0,0);
    if(!bowl && thickness==.2f) testLink(.8f,0,0);
    if(!reverse && foot==absent)
      for(float tilt:{0.f,.12f}) for(float speed:{0.f,.25f}) testLink(.5f,tilt,speed);
  };
  for(bool bowl:{false,true}) for(float thickness:{.2f,.4f,.8f,1.2f}) vesselCase(bowl,thickness);
  vesselCase(false,.5f);
  vesselCase(false,.9f);
  vesselCase(false,.1f);
  vesselCase(false,.1875f,false,across);
  vesselCase(false,.2f,true);
  vesselCase(false,.2f,false,beside);
}

// Scale 100 mm to one grid unit. The pressure link goes from x=0
// to x=1. No sample at either end lies inside the 10 mm plate.
void closedPlate(Device &device) {
  for (float pivot:{0.f,2.f}) for (bool hull:{false,true}) {
    Fixture f(device);
    Shape plate{hull ? "CONVEX_HULL":"MESH",2,{}};
    auto vertex=[&](int i) {
      auto &v=plate.data;
      v.push_back(pivot+((i&4) ? .05f:-.05f));
      v.push_back((i&2) ? 2.f:-2.f);
      v.push_back((i&1) ? 2.f:-2.f);
    };
    if(hull) for(int i=0;i<8;++i) vertex(i);
    else {
      int quads[][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
      for(auto &q:quads) for(int i:{0,1,2,0,2,3}) vertex(q[i]);
    }
    auto mesh=f.assets.insert(encode_shape(plate));
    f.init({{1,mesh,one,0}});
    auto p=f.pose({1},{{.5f-pivot,3,3}});
    f.service->prepare(f.step,{p,p,1,{}});
    auto result=f.faces(.5f,-1,true);
    f.run();
    CHECK(result.first[face_slots+negative_face(0,cell(1,3,3))]==1);
    CHECK(result.first[face_slots+negative_face(0,cell(1,6,3))]==0);
    // One row of the sixteen quadrature rays is wholly inside
    // the divider. Neither end crosses a triangle.
    auto t=f.pose({1},{{.5f,3.125f-pivot,3}});
    t.pieces.columns["orient"]=f.col<Quat>({{0,0,std::sqrt(.5f),std::sqrt(.5f)}});
    f.service->prepare(f.step,{t,t,1,{}});
    result=f.faces(.5f,-1,true);
    f.run();
    CHECK(near(result.first[face_slots+negative_face(0,cell(1,3,3))],.25f));
  }
}
// Parallel links behind a single zero-margin facet do not lie
// inside a solid, even when a ray to positive X hits the mesh.
void openPlate(Device &device) {
  Fixture f(device);
  auto mesh=f.assets.insert(encode_shape({"MESH",2,{
    0,-2,-2, 0,2,-2, 0,2,2, 0,-2,-2, 0,2,2, 0,-2,2}}));
  f.init({{1,mesh,one,0}});
  auto p=f.pose({1},{{-.05f,3,3}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  CHECK(result.first[face_slots+negative_face(1,cell(0,4,3))]==0);
  CHECK(result.first[face_slots+negative_face(0,cell(0,3,3))]==1);
}
// A loose open panel must neither hollow a closed component nor
// supply crossings to its ray test. Interleave both sets of facets.
void mixedMesh(Device &device) {
  Shape cube{"MESH",2,{}}, panel{"MESH",2,{
    2,-1,-1, 2,1,-1, 2,1,1, 2,-1,-1, 2,1,1, 2,-1,1}};
  int quads[][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
  for(auto &q:quads) for(int j:{0,1,2,0,2,3})
    for(int k:{4,2,1}) cube.data.push_back((q[j]&k) ? 1.f:-1.f);
  for(bool merged:{false,true}) {
    Fixture f(device);
    if(merged) {
      cube.data.insert(cube.data.begin()+9,panel.data.begin(),panel.data.end());
      f.init({{1,f.assets.insert(encode_shape(cube)),one,0}});
    } else {
      f.init({{1,f.assets.insert(encode_shape(cube)),one,0},
              {2,f.assets.insert(encode_shape(panel)),one,0}});
    }
    auto p=merged ? f.pose({1},{{0,3,3}}):f.pose({1,2},{{0,3,3},{0,3,3}});
    f.service->prepare(f.step,{p,p,1,{}});
    auto hit=f.points(.5f,{{.25f,3,3},{1.75f,3,3},{2.25f,3,3}});
    f.run();
    CHECK(near(hit.d[0],-.75f));
    CHECK(near(hit.d[1],.25f));
    CHECK(near(hit.d[2],.25f));
    // Halfway between pressure nodes, a zero-volume membrane still
    // blocks every crossing. Parallel links must stay open.
    auto q=merged ? f.pose({1},{{.5f,3,3}}):f.pose({1,2},{{.5f,3,3},{.5f,3,3}});
    f.service->prepare(f.step,{q,q,1,{}});
    auto result=f.faces(.5f,-1,true);
    f.run();
    CHECK(result.first[face_slots+negative_face(0,cell(3,3,3))]==1);
    CHECK(result.first[face_slots+negative_face(1,cell(2,4,3))]==0);
  }
  // Two open components can also span more than two cells together.
  Fixture f(device);
  auto pair=panel;
  for(size_t j=0;j<panel.data.size();++j)
    pair.data.push_back(panel.data[j]+(j%3 ? 0.f:3.f));
  f.init({{1,f.assets.insert(encode_shape(pair)),one,0}});
  auto q=f.pose({1},{{.5f,3,3}});
  f.service->prepare(f.step,{q,q,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  for(int x:{3,6}) {
    CHECK(result.first[face_slots+negative_face(0,cell(x,3,3))]==1);
    CHECK(result.first[face_slots+negative_face(1,cell(x-1,4,3))]==0);
  }
  // A small panel exactly at the pressure node misses every ray.
  // Do not promote that one endpoint to a closed face.
  Fixture small(device);
  for(size_t j=0;j<panel.data.size();++j)
    if(j%3) panel.data[j]*=.05f;
  small.init({{1,small.assets.insert(encode_shape(panel)),one,0}});
  auto node=small.pose({1},{{0,3,3}});
  small.service->prepare(small.step,{node,node,1,{}});
  auto open=small.faces(.5f,-1,true);
  small.run();
  CHECK(open.first[face_slots+negative_face(0,cell(3,3,3))]==0);
  CHECK(open.first[face_slots+negative_face(1,cell(2,4,3))]==0);
}
// The far component changes the asset bounds but cannot reach the
// local pressure stencil. Interleave its facets to exercise rest IDs.
void componentMatrix(Device &device) {
  enum Piece { Thin, Thick, Panel, Tiny };
  auto part=[](Piece kind) {
    Shape s{"MESH",2,{}};
    float half=kind==Thick ? 1.5f:.05f;
    float span=kind==Tiny ? .05f:2.f;
    int quads[][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
    for(auto &q:quads) {
      for(int j:{0,1,2,0,2,3}) {
        float x=kind==Tiny ? 0.f:.5f;
        if(kind<=Thick) x+=q[j]&4 ? half:-half;
        s.data.insert(s.data.end(),{x,q[j]&2 ? span:-span,q[j]&1 ? span:-span});
      }
      if(kind>=Panel) break;
    }
    return s;
  };
  auto join=[](Shape near,Shape far) {
    for(size_t i=0;i<far.data.size();i+=3) far.data[i]+=8.f;
    near.data.insert(near.data.begin()+9,far.data.begin(),far.data.end());
    return near;
  };
  auto sample=[&](Shape s,const Shape *deformed=nullptr,float margin=0,bool checkLoad=false) {
    Fixture f(device);
    auto mesh=f.assets.insert(encode_shape(s));
    if(margin>0) {
      Shape group{"COMPOUND"};
      group.children.push_back({mesh,{0,0,0},identity,one,margin});
      mesh=f.assets.insert(encode_shape(group));
    }
    f.init({{1,mesh,one,0}},{1,32,1024,1024,128,128,1});
    auto p=f.pose({1},{{0,3,3}});
    std::vector<Deformation> changes;
    if(deformed) {
      std::vector<Vec3> vertices;
      auto &v=deformed->data;
      for(size_t i=0;i<v.size();i+=3) vertices.push_back({v[i],v[i+1],v[i+2]});
      changes.push_back({1,.5f,f.col(vertices)});
    }
    f.service->prepare(f.step,{p,p,1,changes});
    PressureLoad *load=nullptr;
    auto faces=f.faces(.5f,-1,true,0,checkLoad ? &load:nullptr);
    f.run();
    if(checkLoad) {
      auto covered=faces.first[face_slots+negative_face(1,cell(1,3,3))];
      CHECK(std::abs(covered-load->liquidImpulse(1))<1.e-6);
    }
    std::vector<float> measured;
    for(int axis=0;axis<3;++axis) for(int x:{1,0,2}) for(int y=1;y<=5;++y) for(int z=1;z<=5;++z)
      measured.push_back(faces.first[face_slots+negative_face(axis,cell(x,y,z))]);
    return measured;
  };
  for(auto kind:{Thin,Thick,Panel,Tiny}) {
    auto isolated=sample(part(kind));
    CHECK(isolated[12]==(kind==Tiny ? 0.f:1.f));
    for(auto far:{Panel,Thick,Thin,Tiny}) {
      auto paired=sample(join(part(kind),part(far)));
      CHECK(paired==isolated);
    }
  }
  // A small open child with a margin is a finite shell. A far
  // closed companion must not turn it into a zero-thickness sheet.
  auto small=part(Panel);
  for(size_t i=0;i<small.data.size();i+=3) {
    small.data[i]=.25f;
    small.data[i+1]*=.1f;
    small.data[i+2]*=.1f;
  }
  auto partial=sample(small,nullptr,.01f);
  CHECK(partial[12]>0 && partial[12]<1);
  CHECK(sample(join(small,part(Thick)),nullptr,.01f)==partial);
  // A shell buried inside a box cannot shorten its interior
  // distance or supply the motion for a parallel pressure link.
  auto wall=part(Thick);
  for(size_t i=0;i<wall.data.size();i+=3) wall.data[i]-=1.7f;
  for(size_t i=0;i<small.data.size();i+=3) small.data[i]=.10f;
  // The wall ends at x=.3. Parallel rays at y=.375 miss a thin
  // plate just below them, even though it is closer to the clipped
  // centroid x=.15 than the wall. Only the wall supplies its speed.
  {
    auto mesh=wall,plate=part(Thin);
    for(size_t i=0;i<plate.data.size();i+=3) {
      std::swap(plate.data[i],plate.data[i+1]);
      plate.data[i+1]-=.2f;
    }
    mesh.data.insert(mesh.data.end(),plate.data.begin(),plate.data.end());
    Fixture f(device);
    f.init({{1,f.assets.insert(encode_shape(mesh)),one,0}});
    auto p=f.pose({1},{{0,3,3}}),q=p;
    p.pieces.columns["scale"]=f.col<Vec3>({{.875f,1,1}});
    q.pieces.columns["scale"]=f.col<Vec3>({{1.125f,1,1}});
    f.service->prepare(f.step,{p,q,1,{}});
    auto [area,speed]=f.faces(.5f,-1,true);
    f.run();
    auto link=face_slots+negative_face(0,cell(1,3,3));
    CHECK(near(area[link],.3f) && near(speed[link],.075f));
  }
  auto solid=sample(wall,nullptr,.01f);
  wall.data.insert(wall.data.begin()+9,small.data.begin(),small.data.end());
  CHECK(sample(wall,nullptr,.01f)==solid);
  // Pose bounds must follow the component, even when the rest
  // component is thick and its far neighbour never moves.
  auto flat=join(part(Thin),part(Panel));
  CHECK(sample(join(part(Thick),part(Panel)),&flat)==sample(part(Thin)));
  // A plate lies below the surface of a thick box. The parallel
  // ray at x=1.125 misses it and clips the same 0.20 cell on the
  // outer side as it did before the insertion. Check the endpoint
  // both within the hollow layer and just outside it.
  auto outer=part(Thick);
  for(size_t i=0;i<outer.data.size();i+=3) outer.data[i]-=.8f;
  constexpr int parallel=75+12;
  auto expected=sample(outer)[parallel];
  CHECK(near(expected,.7f));
  for(float offset : {.53f,.57f}) {
    auto inner=part(Thin);
    for(size_t i=0;i<inner.data.size();i+=3) {
      inner.data[i]+=offset;
      inner.data[i+1]*=.75f;
      inner.data[i+2]*=.75f;
    }
    auto nested=outer;
    nested.data.insert(nested.data.end(),inner.data.begin(),inner.data.end());
    auto actual=sample(nested,nullptr,0,true)[parallel];
    CHECK(near(actual,expected));
  }
}
void hullEndpoint(Device &device) {
  Fixture f(device);
  auto hull=f.assets.insert(encode_shape({"CONVEX_HULL",2,
    {-2,-1,-2, 2,-1,-2, -2,1,-2, 2,1,-2, -2,-1,2, 2,-1,2, -2,1,2, 2,1,2}}));
  f.init({{1,hull,one,0}});
  // The upper side coincides with the link edge at y=3.5 up to
  // pose roundoff. A microscopic slit would wet a sealed cavity.
  auto p=f.pose({1},{{-.5f,2.5f-1.e-6f,3}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  CHECK(result.first[face_slots+negative_face(0,cell(0,3,3))]==1);
}
void sheetByWall(Device &device) {
  Fixture f(device);
  auto plate=f.assets.insert(encode_shape({"BOX",2,{.08f,2,2}}));
  auto wall=f.assets.insert(encode_shape({"BOX",2,{2,1,2}}));
  f.init({{1,plate,one,0},{2,wall,one,0}});
  // Rays at y=3.375 miss the sheet through the pressure node,
  // but the wall starting at 3.4 clips their quadrature volume.
  auto p=f.pose({1,2},{{0,3,3},{-.5f,4.4f,3}});
  auto q=f.pose({1,2},{{0,3,3},{.5f,4.4f,3}});
  p.pieces.columns["orient"]=f.col<Quat>({{0,0,std::sin(.39269908f),std::cos(.39269908f)},{0,0,0,1}});
  q.pieces.columns["orient"]=p.pieces.columns["orient"];
  f.service->prepare(f.step,{p,q,1,{}});
  auto result=f.faces(.5f,-1,true);
  f.run();
  auto link=face_slots+negative_face(0,cell(1,3,3));
  CHECK(result.first[link]==1);
  // The wall carries the outer tenth at unit speed, the sheet is still.
  CHECK(near(result.second[link],.1f));
}
// A 1 mm baffle between 50 mm pressure nodes. Baking the rotation
// into the imported corners must preserve all sixteen crossings.
void sawtooth(Device &device,bool applied) {
  Fixture f(device);
  Shape plate{"MESH",2,{}};
  // Five long ramps with a short return. Every corner lies inside
  // the same 1.1-cell slab even though most normals are tilted.
  auto vertex=[&](int i) {
    float x=(i&1 ? .05f:-.05f)+((i/4)%2 ? .5f:-.5f);
    float y=(i/8)*10.1f+((i/4)%2 ? 10.f:0.f)-5;
    float z=i&2 ? 3.f:-3.f;
    float c=std::sqrt(.5f);
    plate.data.insert(plate.data.end(),{applied ? c*(x-y):x,applied ? c*(x+y):y,z});
  };
  auto face=[&](int a,int b,int c,int d) {
    for(int j:{a,b,c,a,c,d}) vertex(j);
  };
  for(int i=0;i<40;i+=4) for(int k:{0,1}) {
    face(i+k,i+k+2,i+k+6,i+k+4);
    face(i+2*k,i+2*k+1,i+2*k+5,i+2*k+4);
  }
  for(int i:{0,40}) face(i,i+1,i+3,i+2);
  f.init({{1,f.assets.insert(encode_shape(plate)),one,0}});
  auto p=f.pose({1},{{.5f,3,3}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto area=f.faces(.5f,-1,true).first;
  f.run();
  float covered=area[face_slots+negative_face(0,cell(1,3,3))];
  std::cout<<"sawtooth "<<applied<<" coverage "<<covered<<std::endl;
  CHECK(covered==1);
}
void appliedRotation(Device &device) {
  for(bool applied:{false,true}) {
    Fixture f(device);
    Shape plate{"MESH",2,{}};
    int quads[][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
    for(auto &q:quads) for(int j:{0,1,2,0,2,3}) {
      float x=q[j]&4 ? .01f:-.01f, y=q[j]&2 ? 2.f:-2.f;
      float c=std::sqrt(.5f);
      plate.data.insert(plate.data.end(),{applied ? c*(x-y):x,applied ? c*(x+y):y,q[j]&1 ? 2.f:-2.f});
    }
    f.init({{1,f.assets.insert(encode_shape(plate)),one,0}});
    auto p=f.pose({1},{{.5f,3,3}});
    if(!applied) p.pieces.columns["orient"]=f.col<Quat>({{0,0,.38268343f,.92387953f}});
    f.service->prepare(f.step,{p,p,1,{}});
    auto area=f.faces(.5f,-1,true).first;
    f.run();
    auto index=face_slots+negative_face(0,cell(1,3,3));
    CHECK(area[index]==1);
  }
}
// A diamond with 0.884-cell edges spans 1.25 cells in world axes.
// It cuts individual rays but cannot seal the whole pressure node.
void smallDiamond(Device &device,bool fan,bool shell) {
  Fixture f(device);
  Shape plate{"MESH",2,{}};
  int quads[][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
  auto vertex=[&](int i) {
    float y=i&2 ? .3125f:-.3125f, z=i&1 ? .3125f:-.3125f;
    plate.data.insert(plate.data.end(),{shell ? 0.f:(i&4 ? .0625f:-.0625f),y-z,y+z});
  };
  for(auto &q:quads) {
    if(shell && q!=quads[0]) break;
    if(fan && (q[0]&4)==(q[2]&4)) {
      for(int j=0;j<4;j++) {
        vertex(q[j]); vertex(q[(j+1)%4]);
        plate.data.insert(plate.data.end(),{shell ? 0.f:(q[0]&4 ? .0625f:-.0625f),0,0});
      }
    } else for(int j:{0,1,2,0,2,3}) vertex(q[j]);
  }
  f.init({{1,f.assets.insert(encode_shape(plate)),one,shell ? .0625f:0.f}});
  auto p=f.pose({1},{{0,3,3}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto area=f.faces(.5f,-1,true).first;
  f.run();
  float covered=area[face_slots+negative_face(0,cell(1,3,3))];
  CHECK(covered>0 && covered<1);
}
// At the index threshold the far side still determines the sign at
// the near wall, and the last side can win after several empty ranges.
void facetRanges(Device &device,bool offset) {
  Fixture f(device);
  Shape box{"MESH",2,{}};
  for(int a=0;a<3;++a) for(float side:{-1.f,1.f})
    for(int u=-2;u<2;++u) for(int v=-2;v<2;++v)
      for(int k:{0,1,3,0,3,2}) {
        Vec3 p{};
        p[a]=side;
        p[(a+1)%3]=.5f*float(u+(k&1));
        p[(a+2)%3]=.5f*float(v+(k>>1));
        box.data.insert(box.data.end(),p.begin(),p.end());
      }
  // Keep the same contact in world space with the pivot outside
  // both components and the offset axis mirrored.
  if(offset) {
    auto second=box.data;
    for(size_t i=1;i<box.data.size();i+=3) {
      box.data[i]+=8;
      second[i]+=12;
    }
    box.data.insert(box.data.end(),second.begin(),second.end());
  }
  Vec3 scale={2,-1,.5f};
  f.init({{1,f.assets.insert(encode_shape(box)),scale,0}});
  auto pose=f.pose({1},{{0,offset ? 8.f:0.f,0}});
  pose.pieces.columns["scale"]=f.col<Vec3>({scale});
  f.service->prepare(f.step,{pose,pose,1,{}});
  auto hit=f.points(.5f,{{-1.875f,.25f,.125f},{0,0,.75f},{0,-1.25f,0}});
  auto links=f.col<Vec3>({{0,0,.25f},{0,0,.75f},{0,0,.75f},{0,0,1}});
  auto result=f.buffer(nullptr,2,4).pages[0];
  f.service->segments(f.step,.5f,links.pages[0],2,result);
  auto mask=f.read<uint32_t>(result);
  f.run();
  CHECK(near(hit.d[0],-.125f) && near(hit.d[1],.25f) && near(hit.d[2],.25f));
  CHECK(mask[0]==1 && mask[1]==0);
}
// A link crosses a box whose width is less than one bisection step.
void narrowLink(Device &device) {
  Fixture f(device);
  f.init({{1,f.assets.insert(encode_shape({"BOX",2,{0x1p-32f,1,1}})),one,0}});
  auto p=f.pose({1},{{-.3749f,0,0}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto links=f.col<Vec3>({{-.75f,0,0},{0,0,0},{-.75f,0,0},{-.4f,0,0}});
  auto result=f.buffer(nullptr,2,4).pages[0];
  f.service->segments(f.step,.5f,links.pages[0],2,result);
  auto mask=f.read<uint32_t>(result);
  f.run();
  CHECK(mask[0]==1 && mask[1]==0);
}
// A 10 Pa head over one 0.1 mm face for one millisecond supplies
// 1e-10 N s. Each of the sixteen patches is below one Q32 unit.
void finePressure(Device &device) {
  PressureLoad start{},end{};
  start.linear[0]=end.linear[0]=1ll<<32;
  end.detail[0]=128;
  CHECK(end.liquidImpulse(0,start)==0x1p-57 && start.liquidImpulse(0,end)==-0x1p-57);
  constexpr float h=.0001f;
  Fixture f(device);
  auto panel=f.assets.insert(encode_shape({"BOX",2,{2*h,.01f*h,2*h}}));
  f.init({{1,panel,one,0}},{h,16,1024,1024,128,24,4});
  auto p=f.pose({1},{{.5f*h,2.5f*h,3.5f*h}});
  f.service->prepare(f.step,{p,p,1,{}});
  for(float sign:{1.f,-1.f}) {
    PressureLoad *load=nullptr;
    auto area=f.faces(.5f,-1,true,0,&load,h,sign*10,.001f).first;
    f.run();
    CHECK(area[face_slots+negative_face(1,cell(1,3,3))]==1);
    liquid::Mobility body{};
    body.inverseMass=1.e8f;
    body.inverseInertia[0][0]=body.inverseInertia[2][2]=1.e16f;
    auto v=liquid::recoil({body},load,{{}},1);
    std::cout<<"fine velocity "<<v[0][1]<<" spin "<<v[0][3]<<" "<<v[0][5]<<std::endl;
    CHECK(std::abs(v[0][1]-.01f*sign)<1.e-7f);
    for(int a:{3,5}) CHECK(std::abs(v[0][a]-50*sign)<.01f);
  }
}
// A narrow bevel can contain the largest triangle if the two broad
// faces are subdivided. Its 45-degree normal is not the wall normal.
void beveledPlate(Device &device) {
  Fixture f(device);
  Shape plate{"MESH",2,{}};
  std::vector<Vec3> ring;
  for(float s:{1.f,-1.f}) {
    for(int j=-16;j<=16;j++) ring.push_back({s*.25f,s*j/8.f,0});
    ring.push_back({0,s*2.25f,0});
  }
  auto vertex=[&](Vec3 v,float z) { plate.data.insert(plate.data.end(),{v[0],v[1],z}); };
  for(size_t j=0;j<ring.size();j++) {
    auto a=ring[j], b=ring[(j+1)%ring.size()];
    for(float z:{-3.f,3.f}) {
      vertex(a,z); vertex(b,z); vertex({},z);
      vertex(a,z); vertex(b,z); vertex(z>0 ? a:b,-z);
    }
  }
  f.init({{1,f.assets.insert(encode_shape(plate)),one,0}});
  auto p=f.pose({1},{{.5f,3,3}});
  f.service->prepare(f.step,{p,p,1,{}});
  auto area=f.faces(.5f,-1,true).first;
  f.run();
  CHECK(area[face_slots+negative_face(0,cell(1,3,3))]==1);
}
// Nearly every point is extreme. An exhaustive search visits over
// eleven billion edge pairs before the first pressure sample.
void roundedHull(Device &device) {
  Assets assets;
  Shape shape{"CONVEX_HULL",2,{}};
  constexpr int count=50000;
  for(int i=0;i<count;++i) {
    double z=(i+.5)*2/count-1,r=std::sqrt(1-z*z),a=i*2.399963229728653;
    shape.data.insert(shape.data.end(),{float(r*std::cos(a)),float(r*std::sin(a)),float(z)});
  }
  auto hash=assets.insert(encode_shape(shape));
  auto service=colliders(assets,{{1,hash,{1,1,.75f},0}},{1,0,1,1,1},device.limits());
  CHECK(service->receivers()==std::vector<Id>{1});
}

void silhouette(Device &device) {
  Fixture f(device);
  auto sphere = f.assets.insert(encode_shape({"SPHERE", 2, {.5f}}));
  f.init({{1, sphere, one, 0}});
  // Closest quadrature sample is .6 from the sphere axis. No dual edge hits.
  auto p = f.pose({1}, {{0, 2.025f, 3.125f}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto result = f.faces(.5f);
  f.run();
  auto index = face_slots + negative_face(0, cell(0, 3, 3));
  CHECK(result.first[index] == 0);
  p = f.pose({1}, {{0, 2.126f, 3.125f}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto grazing = f.faces(.5f);
  f.run();
  CHECK(grazing.first[index] == 1.f / 16);
}
}  // namespace
int main() {
  try {
    added_mass();
    auto device = physika::gpu::open(nullptr);
    if (device->limits().bindings < physika::gpu::collider_bindings) return 77;
    std::cout << device->limits().device << std::endl;
    pipeFlow(*device,false);
    pipeFlow(*device,true);
    pipeFlow(*device,true,1.3f,3);
    pipeFlow(*device,false,1);
    vessel(*device);
    clothStaging(device->limits());
    slicedPoints(*device);
    orderedQueries(*device);
    offsetEndpoint(*device);
    offsetContact(*device);
    coplanarStencil(*device);
    shardCapacity(device->limits());
    facetBinding(device->limits());
    for(bool applied:{false,true}) sawtooth(*device,applied);
    diagonal(*device);
    paddle(*device);
    narrowLink(*device);
    for(bool offset:{false,true}) facetRanges(*device,offset);
    for(bool shell:{false,true}) for(bool fan:{false,true}) smallDiamond(*device,fan,shell);
    beveledPlate(*device);
    finePressure(*device);
    appliedRotation(*device);
    if (device->limits().bindings >= pressure::Solver::bindings_count) room(*device);
    returning(*device, 1);
    returning(*device, 1024);
    overlap(*device);
    adjacentBoxes(*device);
    compactBox(*device);
    roundedBoxCorner(*device);
    sheetBehindBox(*device);
    foldedSheet(*device);
    grazingSheet(*device);
    translatingPlate(*device);
    sheetByWall(*device);
    sharedEdge(*device);
    closedPlate(*device);
    openPlate(*device);
    mixedMesh(*device);
    componentMatrix(*device);
    hullEndpoint(*device);
    touchingWalls(*device);
    touchingShapes(*device);
    collapsedScale(*device);
    pairedScale(*device);
    buriedLink(*device,false);
    buriedLink(*device,true);
    releaseCorner(*device, false);
    releaseCorner(*device, true);
    releaseCorner(*device, true, 2);
    obliqueCorner(*device);
    auto floorImpulse=squeezeRecoil(*device,Support::fixed);
    squeezeRecoil(*device,Support::tank,floorImpulse);
    squeezeRecoil(*device,Support::mobile);
    squeezeRecoil(*device,Support::corner);
    squeezeRecoil(*device,Support::animated);
    squeezeRecoil(*device,Support::perpendicular);
    squeezeRecoil(*device,Support::independent);
    partitionedSlit(*device,false);
    partitionedSlit(*device,true);
    partitionedSlit(*device,false,0);
    partitionedSlit(*device,false,.25f,4096);
    partitionedSlit(*device,false,.0009765625f,7168);
    partitionedSlit(*device,false,12*std::numeric_limits<float>::epsilon());
    closingCorner(*device,false);
    closingCorner(*device,true);
    closingCorner(*device,false,true);
    for(bool endpoint : {false,true}) {
      closingWedge(*device,0,endpoint);
      closingWedge(*device,.71f,endpoint);
    }
    deform(*device);
    deformedStencil(*device);
    hierarchy(*device);
    distantOverlap(*device);
    closed(*device);
    compound(*device);
    overflow(*device);
    emitter_reach(*device);
    emitter_bounds(*device);
    strips(*device);
    roundedHull(*device);
    silhouette(*device);
    growth(*device);
  } catch (const physika::core::Error &e) {
    std::cerr << e.what() << " " << e.path << std::endl;
    return e.code == "gpu.absent" ? 77 : 1;
  }
}
