// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solvers/liquid/contact.h"
#include "core/intent.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace physika::liquid;
namespace {
void close(double got,double want,int line) {
  if(!(std::abs(got-want)<2.e-7*(1+std::abs(want)))) {
    std::cerr<<"line "<<line<<" got "<<got<<" expected "<<want<<'\n';
    throw std::runtime_error("joint pressure");
  }
}
#define CLOSE(x,y) close((x),(y),__LINE__)

// A piston drives a plug of length L into air. The pressure gradient
// accelerates the entire plug. Neither mass can change the total momentum.
void piston(physika::gpu::Device &device,double ratio,double speed) {
  constexpr int n=12;
  constexpr double mass=2, added=mass*(n-.5);
  Mobility plate{};
  double m=ratio*added;
  plate.inverseMass=float(1/m);
  Joint s(n,{plate},mass);
  for(int i=1;i<n;i++) s.link(i-1,i,1);
  s.vent(n-1,2);
  s.wall(0,0,0,-1,{});
  s.rhs[0]=speed;
  auto r=s.solve(1.e-11,device,{});
  double v=speed+r.velocity[0][0];
  CLOSE(v,m*speed/(m+added));
  CLOSE(-r.impulse[0][0]/v,added);
  double water=mass* r.q.back();
  for(int i=1;i<n;i++) {
    CLOSE(r.q[i-1]-r.q[i],v);
    water+=mass*(r.q[i-1]-r.q[i]);
  }
  CLOSE(water+m*v,m*speed);
  // The same plate moving away cannot draw tension.
  s.rhs[0]=-speed;
  auto away=s.solve(1.e-11,device,{});
  CLOSE(away.impulse[0][0],0);
  for(auto q:away.q) CLOSE(q,0);
}

// Fold a column down from atmosphere to a horizontal box bottom.
// Measure head to the pressure sample. Displaced mass is rho A d.
// At the matching draught the entire fluid column remains at rest.
void floating(physika::gpu::Device &device,int n,double ratio) {
  constexpr double kick=.0625, mass=1.;
  double draft=n-.5;
  Mobility box{};
  // The box is half submerged. Its mass is twice the density
  // ratio times the displaced mass. The folded leg adds one
  // displaced mass to the inertia, independently of the box.
  double displaced=draft*mass,body=2*ratio*displaced;
  box.inverseMass=float(1/body);
  Joint s(n,{box},mass);
  s.vent(0,2);
  for(int i=1;i<n;i++) s.link(i-1,i,1);
  s.wall(n-1,0,2,1,{});
  // Jump in vertical incident flux across the turn, then free fall at the box.
  s.rhs[n-1]=kick+kick;
  auto r=s.solve(1.e-11,device,{});
  double v=kick*(displaced-body)/(body+displaced);
  CLOSE(r.velocity[0][2]-kick,v);
  CLOSE(r.impulse[0][2],body*(v+kick));
  for(int i=0;i<n;i++) CLOSE(r.q[i],(i+.5)*(kick-v));
}

// A plate held by one fixed joint along its bottom edge. Integrate
// midpoint pressures and compare to the hydrostatic force and moment.
double supported(physika::gpu::Device &device,int n) {
  constexpr double rho=1000,g=9.81,H=1.25,dt=.002;
  double h=H/n;
  Joint s(n,{Mobility{}},rho*h*h*h);
  s.vent(0,2);
  for(int i=1;i<n;i++) s.link(i-1,i,1);
  s.rhs[n-1]=g*dt;
  for(int i=0;i<n;i++) s.wall(i,0,0,1,{0,0,H-(i+.5)*h});
  auto r=s.solve(1.e-12,device,{});
  double force=r.impulse[0][0]/(h*dt);
  double moment=r.impulse[0][4]/(h*dt);
  CLOSE(force,.5*rho*g*H*H);
  CLOSE(r.velocity[0][0],0);
  CLOSE(moment,rho*g*H*H*H/6 + rho*g*H*h*h/12);
  return moment-rho*g*H*H*H/6;
}

void changing_wet_set(physika::gpu::Device &device) {
  // Opposed films leave a dry interval [0,1]. The moving plate
  // compresses the stiffer film only while its end speed exceeds 1.
  Mobility plate{};
  plate.inverseMass=1;
  for(double free:{2.,.5,-1.}) {
    Joint s(2,{plate},1);
    s.vent(0,.2); s.vent(1,.01);
    s.wall(0,0,0,1,{}); s.wall(1,0,0,-1,{});
    s.rhs={-free,free-1};
    auto r=s.solve(1.e-10,device,{});
    CLOSE(free+r.velocity[0][0],free>1 ? (free+100)/101 : free<0 ? free/6:free);
    CLOSE(r.q[0]*r.q[1],0);
  }
  // The unconstrained solve gives both layers negative pressures.
  // Once the expanding layer separates, the weak compressions in
  // the other layer reinforce one another along its length.
  constexpr uint32_t n=144;
  constexpr double tolerance=1.e-6;
  Joint column(2*n,{},1);
  std::vector<physika::core::Key> keys(2*n);
  for(uint32_t i=0;i<n;++i) {
    keys[i]={int(i),0,0};
    keys[n+i]={int(i),1,0};
    if(i) column.link(i-1,i,1);
    column.link(i,n+i,1);
    column.vent(n+i,1);
    column.rhs[i]=(i ? .9 : 2.)*tolerance;
    column.rhs[n+i]=-20*tolerance;
  }
  auto result=column.solve(tolerance,device,keys);
  if(!(result.residual<=tolerance && result.q[n-1]>0 && result.q.back()==0))
    throw std::runtime_error("lost pressure along the separating layer");

  // Sealed fluid cannot discard a compatible rigid response.
  Joint plug(1,{plate},1);
  plug.wall(0,0,0,1,{});
  plug.rhs[0]=3;
  auto closed=plug.solve(1.e-10,device,{});
  CLOSE(closed.velocity[0][0],3);
  CLOSE(closed.discarded[0],0);
}

// Prescribe the KKT answer independently. Clipping a negative pressure
// before deciding which closed constraints to release invalidates the
// reaction on the other side of the same body.
void mixed(physika::gpu::Device &device) {
  constexpr int n=64;
  Mobility plate{};
  plate.inverseMass=10;
  Joint s(n,{plate},1);
  double q[n],a[n],sum=0;
  for(int i=0;i<n;++i) {
    q[i]=i%3==0 ? 0. : (i*17%43+1)*.01;
    a[i]=(i*23%11-5)*.2;
    sum+=q[i]*a[i];
    s.wall(i,0,0,a[i],{});
    s.vent(i,.01);
    if(i) s.link(i-1,i,1);
  }
  for(int i=0;i<n;++i) {
    s.rhs[i]=.01*q[i]+a[i]*10*sum;
    if(!q[i]) s.rhs[i]-=.1;
    if(i) s.rhs[i]+=q[i]-q[i-1];
    if(i+1<n) s.rhs[i]+=q[i]-q[i+1];
  }
  auto r=s.solve(1.e-10,device,{});
  for(int i=0;i<n;++i) CLOSE(r.q[i],q[i]);
}

void sealed(physika::gpu::Device &device) {
  Joint fixed(1,{Mobility{}},1);
  fixed.wall(0,0,0,1,{});
  fixed.rhs[0]=1;
  CLOSE(fixed.solve(1.e-10,device,{}).discarded[0],-1);
  Joint separating(2,{},1);
  separating.link(0,1,1);
  separating.rhs={2,-3};
  auto release=separating.solve(1.e-10,device,{});
  CLOSE(release.q[0],2); CLOSE(release.q[1],0);
  Mobility plate{};
  plate.inverseMass=1;
  Joint pair(2,{plate},1);
  pair.wall(0,0,0,1,{}); pair.wall(1,0,0,-1,{});
  pair.rhs={3,1};
  auto r=pair.solve(1.e-10,device,{});
  CLOSE(r.discarded[0],-2); CLOSE(r.discarded[1],-2);
  CLOSE(r.velocity[0][0],1);
  Mobility slow=plate;
  slow.group=1;
  slow.inverseMass=1.f/1024;
  Joint separate(4,{plate,slow},1);
  for(int i=0;i<4;i++) separate.wall(i,i/2,0,i%2 ? -1:1,{});
  separate.rhs={2.+1./32,2.-1./32,3,1};
  auto independent=separate.solve(1.e-10,device,{});
  for(auto value:independent.discarded) CLOSE(value,-2);
  CLOSE(independent.velocity[1][0],1);
  pair.rhs={1,-3};
  r=pair.solve(1.e-10,device,{});
  CLOSE(r.discarded[0],0); CLOSE(r.discarded[1],0);
  CLOSE(r.velocity[0][0],1);
}

// A vertical hinge at x=-1 carries a box of mass 2 and yaw inertia 4.
// The centre moves at angular speed times radius. The impulse sees
// inertia 4+2 about the hinge. Latching x=+1 removes the last mode.
void supported_hinge(physika::gpu::Device &device) {
  Mobility body{};
  body.inverseMass=.5f;
  for(int a=0;a<3;++a) body.inverseInertia[a][a]=.25f;
  body.constrain({1,0,0,0,0,0});
  body.constrain({0,1,0,0,0,-1});
  body.constrain({0,0,1,0,1,0});
  body.constrain({0,0,0,1,0,0});
  body.constrain({0,0,0,0,1,0});
  body.constrain({0,0,1,0,0,0}); // redundant
  CLOSE(Response({body}).rank(),5);
  auto project=[&] {
    Joint s(1,{body},1);
    s.wall(0,0,1,1,{});
    s.vent(0,1);
    s.rhs[0]=7;
    return s.solve(1.e-11,device,{});
  };
  auto free=project();
  CLOSE(free.impulse[0][1],6);
  CLOSE(free.velocity[0][1],1);
  CLOSE(free.velocity[0][5],1);
  // Of the six N s delivered at the centre, two translate the box.
  // The remaining four go to the bearing, with no moment about it
  // and no transfer to an unrelated moving body.
  Mobility dry{};
  dry.group=1;
  dry.inverseMass=1;
  auto delivered=Response({body,dry}).freePart({free.impulse[0],{}});
  CLOSE(delivered[0][1],2*free.velocity[0][1]);
  CLOSE(delivered[0][5],4*free.velocity[0][5]);
  CLOSE(free.impulse[0][1]-delivered[0][1],4);
  CLOSE(delivered[0][1]+delivered[0][5],free.impulse[0][1]);
  for(auto v:delivered[1]) CLOSE(v,0);
  body.constrain({0,1,0,0,0,1});
  auto held=project();
  CLOSE(held.impulse[0][1],7);
  for(double v:held.velocity[0]) CLOSE(v,0);
}

void sweep_impulse() {
  // The sweep can hit the same receiver twice. The GPU reserves
  // records atomically. Returning the rejected impulse to a float
  // marker must be independent of that reservation order.
  auto replay=[](float a,float b) {
    Mobility plate{};
    plate.inverseMass=1;
    Wrenches load(1);
    load[0][0]=double(a)+b;
    ContactShare pair[]={{0,0,{a,0,0}},{0,0,{b,0,0}}};
    auto scale=contactFractions({plate},load,pair,2,[](unsigned){return 1.;});
    float v=0x1.000002p-1f;
    for(auto &p:pair) v+=float((1-scale[0])*p.impulse[0]);
    return v;
  };
  if(replay(1.f,0x1.8p-24f)!=replay(0x1.8p-24f,1.f))
    throw std::runtime_error("non-repeatable contact recoil");
  // Two independent squeezes share a prescribed floor. Its previous
  // load, and the part from a third marker hitting only the floor,
  // must not take either body's recoil fraction.
  {
    physika::world::PressureLoad wall{};
    addContactLoad(wall,2,-10.);
    addContactLoad(wall,4,7.);
    ContactShare hits[]={{ContactShare::force<<30u,1,{0,0,-2}},
                         {ContactShare::moment<<30u,1,{0,-2,0}},
                         {ContactShare::force<<30u,2,{0,0,-4}},
                         {ContactShare::moment<<30u,2,{0,4,0}}};
    WallReactions ledger;
    for(auto &hit:hits) ledger.take(hit);
    CLOSE(ledger.pairs.size(),2);
    ledger.refund(&wall,{1,.5,.25});
    CLOSE(wall.liquidImpulse(2),-6.);
    CLOSE(wall.liquidImpulse(4),5.);
  }
  // One kg of markers travelling at 1 m/s strikes a 50 gram plate.
  // Splitting the packet cannot change the common speed or its energy.
  for(unsigned n:{1u,4u,128u}) {
    Mobility b{};
    b.inverseMass=20;
    b.inverseInertia[2][2]=4;
    std::vector<ContactShare> hits;
    for(unsigned i=0;i<n;++i) hits.push_back({i,0,{1.f/n,0,0}});
    Wrenches load(1);
    load[0][0]=1;
    auto solve=[&] { return contactFractions({b},load,hits.data(),n,[&](unsigned){return 1./n;})[0]; };
    double j=solve();
    CLOSE(j,1./21);
    CLOSE(1-j,j*20);
    load[0][5]=2;
    CLOSE(solve(),1./37);
    b.constrain({1,0,0,0,0,2});
    CLOSE(solve(),1.);
    auto free=Response({b}).freePart(load)[0];
    for(auto value:free) CLOSE(value,0);
    // An offset anchor redirects the impulse into the permitted spin.
    auto turn=Response({b}).freePart({{1,0,0,0,0,0}})[0];
    CLOSE(20*turn[0]+8*turn[5],0);
    CLOSE(turn[5]-2*turn[0],-2);
  }
}

void fixed_room(physika::gpu::Device &device) {
  Mobility b{};
  b.inverseMass=1;
  for(int a=0;a<3;++a) b.inverseInertia[a][a]=1;
  // Anchor a quarter metre above the COM. No rotational or linear
  // compliance is left, even in a completely sealed pressure row.
  b.constrain({1,0,0,0,0,-.25});
  b.constrain({0,1,0,0,0,0});
  b.constrain({0,0,1,.25,0,0});
  b.constrain({0,0,0,1,0,0});
  b.constrain({0,0,0,0,1,0});
  b.constrain({0,0,0,0,0,1});
  CLOSE(Response({b}).rank(),6);
  Joint room(1,{b},1);
  room.wall(0,0,0,1,{});
  room.rhs[0]=1;
  auto result=room.solve(1.e-12,device,{});
  CLOSE(result.discarded[0],-1);
  CLOSE(result.q[0],0);
  Wrenches load(1),u(1);
  load[0][0]=1;
  Response({b}).apply(load,u,{1,2,3});
  if(u[0]!=Wrench{} || Response({b}).freePart(load)[0]!=Wrench{})
    throw std::runtime_error("fixed wall leaked a free impulse");
}

void rope_stop(physika::gpu::Device &device) {
  Mobility tilted{};
  tilted.inverseMass=1;
  double epsilon=std::sqrt(.75e-12);
  tilted.constrain({1,0,-epsilon});
  tilted.constrain({0,1,-epsilon});
  Response response({tilted});
  Mobility::Support diagonal{{1,1},{},physika::core::absent,true,1};
  CLOSE(response.mobile(0,diagonal,size_t(-1)),false);
  diagonal.self={0,0,1};
  CLOSE(response.mobile(0,diagonal,size_t(-1)),true);

  Mobility b{};
  b.inverseMass=1;
  b.constrain({-1,0,0,0,0,0},physika::core::absent,{},true);
  Joint taut(1,{b},1);
  taut.wall(0,0,0,1,{});
  taut.rhs[0]=1;
  auto r=taut.solve(1.e-10,device,{});
  CLOSE(r.velocity[0][0],0);
  CLOSE(r.discarded[0],-1);
  // A vented column presses along a 1 m/s incident kick. The rope
  // absorbs both. The load for Jolt must contain fluid pressure alone.
  Joint vented(1,{b},1);
  vented.wall(0,0,0,1,{});
  vented.vent(0,1);
  vented.rhs[0]=3;
  vented.incident(Wrenches{{1,0,0,0,0,0}});
  vented.limitMotion(Wrenches{{1,0,0,0,0,0}});
  auto held=vented.solve(1.e-10,device,{});
  CLOSE(held.velocity[0][0],-1);
  CLOSE(held.limitVelocity[0][0],-4);
  CLOSE(held.impulse[0][0],3);
  // A pinned gate seals the room. Its rope's arm can be far shorter
  // than the distance to the centre of pressure.
  for(double arm:{.1,.01,1.,10.}) {
    b.supports.clear();
    b.inverseInertia[2][2]=1;
    b.constrain({1,0,0,0,0,0});
    b.constrain({-1,0,0,0,0,-arm},physika::core::absent,{},true);
    Joint gate(1,{b},1);
    gate.wall(0,0,0,1,{0,-1,0});
    gate.rhs[0]=1;
    auto closed=gate.solve(1.e-9,device,{});
    CLOSE(closed.velocity[0][5],0);
    CLOSE(closed.discarded[0],-1);
  }
  // A small wet patch gives a large ratio of link to room compliance.
  // Test the physical limit deficit, even if the scaled value is tiny.
  b.supports.back().self[5]=-1;
  b.supports.back().deficit=.00005;
  Joint patch(1,{b},1);
  patch.wall(0,0,0,.0001,{0,-1,0});
  auto driven=patch.solve(1.e-9,device,{});
  CLOSE(driven.velocity[0][5],-.00005);
  if(std::abs(driven.discarded[0]+5.e-9)>1.e-10) throw std::runtime_error("missing sealed flux");
}

void tilted_inertia() {
  Mobility b{};
  b.inverseMass=1;
  b.inverseInertia[0]={2,1,0};
  b.inverseInertia[1]={1,2,0};
  b.inverseInertia[2][2]=1;
  b.constrain({0,0,0,1,0,0});
  Wrenches load{{0,0,0,0,1,0}},u(1);
  Response support({b});
  auto free=support.freePart(load);
  CLOSE(free[0][3],-.5);
  CLOSE(free[0][4],1);
  b.supports.clear();
  Response({b}).apply(free,u);
  CLOSE(u[0][3],0);
  CLOSE(u[0][4],1.5);
  b.inverseInertia[0]={};
  b.inverseInertia[1][0]=0;
  auto locked=Response({b}).freePart({{0,0,0,3,1,0}});
  CLOSE(locked[0][3],0);
  CLOSE(locked[0][4],1);
}

// Equal unit masses and yaw inertias give a 1/4 joint impulse.
void linked_hit() {
  Mobility a{},b{};
  a.inverseMass=b.inverseMass=1;
  a.inverseInertia[2][2]=b.inverseInertia[2][2]=1;
  b.group=1;
  for(int k=0;k<2;++k) a.constrain({0,1,0,0,0,1},1,{0,-1,0,0,0,1});
  Wrenches load(2),u(2);
  load[0][1]=1;
  Response pair({a,b});
  CLOSE(pair.rank(),1);
  pair.apply(load,u);
  CLOSE(u[0][1],.75);
  CLOSE(u[1][1],.25);
  CLOSE(u[0][5],-.25);
  CLOSE(u[1][5],-.25);
  CLOSE(u[0][1]+u[0][5],u[1][1]-u[1][5]);
  auto free=pair.freePart(load);
  for(int i=0;i<2;++i) for(int j=0;j<6;++j) CLOSE(free[i][j],u[i][j]);
  CLOSE(free[0][1]+free[1][1],1);
  CLOSE(free[0][5]+free[1][5]+2*free[1][1],0);
  // Both faces see the same linked response even with different packets.
  ContactShare hits[]={{0,0,{0,1,0}},{1,1,{0,2,0}}};
  load[1][1]=2;
  auto scale=contactFractions({a,b},load,hits,2,[](unsigned){return 1.;});
  CLOSE(scale[0],5/9.75);
  CLOSE(scale[1],scale[0]);
  // A fully pinned group with multiple members must not get a
  // residual post-drift impulse when only the second member is hit.
  a.supports.clear();
  a.constrain({0,1,0,0,0,0});
  b.group=a.group;
  auto fixed=Response({a,b}).freePart(load);
  CLOSE(fixed[0][1]+fixed[1][1],0);
}

void shard_clock() {
  struct Scene {
    struct Settings { float dt=1.f/24; int substeps=4; };
    size_t shards=0;
    size_t live_shards() const { return shards; }
    Settings settings() const { return {}; }
    int contactSteps(size_t,float) const { return 1; }
    size_t moving=0;
    Mobility mobility(size_t i) const { Mobility m{}; m.inverseMass=i<moving ? 1:0; return m; }
  } scene;
  using physika::rigid::waterSteps;
  CLOSE(waterSteps(scene,1,0,.05f),1);
  scene.moving=1;
  CLOSE(waterSteps(scene,3,false,.05f),1);
  CLOSE(waterSteps(scene,3,true,.05f),4);
  scene.moving=2;
  CLOSE(waterSteps(scene,3,false,.05f),4);
  scene.moving=0;
  scene.shards=2;
  CLOSE(waterSteps(scene,1,0,.05f),4);

  physika::smoke::Feedback a,b,c;
  c.preceding=&b;
  b.preceding=&a;
  c.drifts=1000;
  CLOSE(replaySteps(c),1);
  a.hits.resize(1000);
  CLOSE(replaySteps(c),1);
  a.intervals.resize(1);
  a.intervals[0].resize(2);
  a.intervals[0][1].impulse[1]=1.f; // Static floor
  CLOSE(replaySteps(c),1);
  a.intervals[0][0].impulse[0]=.1f;
  CLOSE(replaySteps(c),1000);
  a.intervals.clear();
  a.hits[499].late[2]=.25;
  CLOSE(replaySteps(c),1000);
  a.hits[499]={};
  c.substeps=2;
  CLOSE(replaySteps(c),2000);
  c.drifts=2;
  auto request=transportSteps(5,replaySteps(c),{1,1,6});
  CLOSE(request.steps,4);
  CLOSE(request.target,5);
  CLOSE(transportSteps(1,2,{.125f,4,4}).target,8);
  CLOSE(transportSteps(8,2,{2,1,1,false}).target,1);
  for(int clock:{1,2,3,8}) for(float cfl:{.125f,1.f,2.f,3.f}) {
    float previous=10;
    for(int maximum=1;maximum<=100;++maximum) {
      auto sample=transportSteps(20,clock,{cfl,1,maximum});
      CLOSE(std::max(previous,sample.steps),sample.steps);
      previous=sample.steps;
    }
  }
  auto retried=transportSteps(1,2,{.125f,1,4});
  CLOSE(retried.steps,4);
  auto late=retried;
  // Immediate retry accepts only eighths. A later retry cannot
  // repair a quarter of a frame that has already been committed.
  retried.accept(8);
  CLOSE(retried.capped,false);
  late.accept(4);
  late.accept(8);
  CLOSE(late.capped,true);
  a.hits.clear();
  CLOSE(replaySteps(c),2);

  // Reference for the contact shader's moment bins. The Blender
  // timing cases exercise the actual drift through the world solver.
  struct WaterTime { int drift; double late; };
  auto waterTime=[](int drifts,double fraction) {
    double t=std::clamp(fraction,0.,1.)*drifts;
    int j=std::max(0,int(std::ceil(t))-1);
    return WaterTime{j,t-j};
  };
  auto start=waterTime(10,0);
  CLOSE(start.drift,0);
  CLOSE(start.late,0);
  auto sample=waterTime(10,.225);
  CLOSE(sample.drift,2);
  CLOSE(sample.late,.25);
  // Both clock orders and an endpoint strictly inside a rigid step.
  for(int n:{1,3,10,17,20}) {
    std::vector<double> pressure(n),hits(n),time(n);
    for(int j=0;j<10;++j) for(int u=j*n/10;u*10<(j+1)*n;++u) {
      pressure[u]+=physika::rigid::waterShare(j,10,u,n);
      auto sample=waterTime(10,double(u+1)/n);
      if(sample.drift==j) {
        hits[u]++;
        time[u]=(j+sample.late)/10;
      }
    }
    for(int i=0;i<n;++i) {
      CLOSE(pressure[i],1);
      CLOSE(hits[i],1);
      CLOSE(time[i],double(i+1)/n);
    }
  }
}

// Manufacture a positive pressure field. Mix open rows with rows whose
// first cut is in each of the three possible slots, in both link orders.
void apertures(physika::gpu::Device &device) {
  Joint s(8,{},1);
  Joint::Field q{1,3,2,4,5,2,7,6};
  s.vent(0,2);
  s.rhs[0]=2*q[0];
  for(uint32_t i=3;i<q.size();++i) for(uint32_t j=0;j<3;++j) {
    float w=(i==4+j || i==7) ? .2f*(j+1) : 1.f;
    if(j==1) s.link(i,j,w);
    else s.link(j,i,w);
    double flux=w*(q[i]-q[j]);
    s.rhs[i]+=flux;
    s.rhs[j]-=flux;
  }
  auto r=s.solve(1.e-12,device,{});
  for(size_t i=0;i<q.size();++i) CLOSE(r.q[i],q[i]);
}


// Manufacture an exact complementary solution spanning negative tile
// coordinates, cut edges and two unequal moving receivers. Independent
// rigid velocities are computed directly from the prescribed pressure.
void hierarchy(physika::gpu::Device &device) {
  constexpr int nx=48,ny=40,nz=32,n=nx*ny*nz;
  Mobility left{},right{};
  left.group=1; right.group=2;
  left.inverseMass=.5f; right.inverseMass=.125f;
  Joint s(n,{left,right},1);
  std::vector<physika::core::Key> keys;
  Joint::Field q(n);
  for(int z=0;z<nz;++z) for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
    int i=(z*ny+y)*nx+x;
    keys.push_back({x-25,y-19,z-12});
    q[i]=z==nz-1 ? 0:(nz-1-z)*.125;
    if(!q[i]) { s.vent(i,1); s.rhs[i]=-.5; }
    auto edge=[&](int j) {
      float w=i%19==0 ? .375f:1.f;
      s.link(i,j,w);
      double f=w*(q[i]-q[j]);
      s.rhs[i]+=f;
      s.rhs[j]-=f;
    };
    if(x) edge(i-1);
    if(y) edge(i-nx);
    if(z) edge(i-nx*ny);
  }
  s.wall(0,0,0,1,{});
  s.wall(nx-1,1,0,-1,{});
  s.rhs[0]+=.5*q[0];
  s.rhs[nx-1]+=.125*q[nx-1];
  auto solve=[&] { return s.solve(1.e-9,device,keys); };
  auto a=solve(),b=solve();
  if(!(a.residual<=1.e-9) || a.q!=b.q || a.impulse!=b.impulse || a.iterations!=b.iterations)
    throw std::runtime_error("coupled pressure replay");
  for(int i=0;i<n;++i) CLOSE(a.q[i],q[i]);
  CLOSE(a.velocity[0][0],.5*q[0]);
  CLOSE(a.velocity[1][0],-.125*q[nx-1]);
}

void welded(physika::gpu::Device &device) {
  Mobility a{},b{};
  a.inverseMass=b.inverseMass=.5f;
  a.inverseInertia[0][0]=b.inverseInertia[0][0]=.25f;
  a.arm[1]=-1; b.arm[1]=1;
  Joint s(2,{a,b},1);
  s.vent(0,1); s.vent(1,1);
  s.wall(0,0,2,-1,{}); s.wall(1,1,2,1,{});
  s.rhs={3,3};
  auto r=s.solve(1.e-12,device,{});
  CLOSE(r.q[0],2); CLOSE(r.q[1],2);
  CLOSE(r.velocity[0][3],1); CLOSE(r.velocity[1][3],1);
  CLOSE(r.velocity[0][2],-1); CLOSE(r.velocity[1][2],1);
}
}
static void pressure_cases() {
  auto owner=physika::gpu::open();
  auto &device=*owner;
  device.warm(physika::liquid::liquidPressure());
  // Water behind an elbow can reach the outlet, but a sealed pair
  // cannot borrow it. Cancel deficits before relieving the excess.
  {
    Joint elbow(6,{},1);
    elbow.link(0,1,1);
    elbow.link(1,2,1);
    elbow.link(2,3,1);
    elbow.vent(3,1);
    elbow.link(4,5,1);
    Joint::Fill fill{{.75,-.5,.25,0.,4.,1.},.4,1.,{0,0,0,1,0,0}};
    auto r=elbow.solve(1.e-11,device,{},&fill);
    CLOSE(fill.volume[0],.15);
    CLOSE(fill.volume[1],0);
    CLOSE(fill.volume[2],.05);
    CLOSE(r.q[3],.2);
    CLOSE(fill.volume[4],0);
    CLOSE(fill.volume[5],0);
  }
  // Pressure conductance divides by the liquid distance. A quarter
  // cell to atmosphere must not quadruple the physical outlet area.
  for (double excess:{.25,64.}) {
    constexpr float opening=.001f;
    Joint vent(1,{},1);
    vent.vent(0,opening/.25);
    Joint::Fill fill{{excess},.22,2.,{opening}};
    auto r=vent.solve(1.e-11,device,{},&fill);
    CLOSE(r.q[0]/.25,std::min(.22*excess,2.));
  }
  for(double ratio:{.05,.1,.5,1.,2.,10.}) { piston(device,ratio,3); piston(device,ratio,.001); }
  for(int n:{2,5,10,20}) for(double ratio:{.05,.5,1.,10.}) floating(device,n,ratio);
  CLOSE(supported(device,8)/supported(device,16),4);
  // A single open face one float unit below full coverage is enough
  // to remove the constant pressure null space. A rounded diagonal
  // would make the first CG product vanish on this uniform load.
  Joint pinhole(2,{},1);
  pinhole.link(0,1,1);
  pinhole.vent(0,0x1p-24);
  pinhole.rhs={1.e-4,1.e-4};
  auto vented=pinhole.solve(1.e-6,device,{{0,0,0},{1,0,0}});
  if(!(vented.residual<=1.e-6 && vented.q[0]>0))
    throw std::runtime_error("lost weak pressure vent");
  hierarchy(device);
  changing_wet_set(device);
  sealed(device);
  mixed(device);
  supported_hinge(device);
  fixed_room(device);
  rope_stop(device);
  apertures(device);
  welded(device);
}

int main() {
  tilted_inertia();
  linked_hit();
  shard_clock();
  sweep_impulse();
  try {
    pressure_cases();
  } catch(const physika::core::Error &e) {
    if(e.code!="gpu.absent") throw;
    return 77;
  }
  std::cout<<"PASS joint water\n";
}
