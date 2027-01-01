// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solvers/liquid/capacity.h"
#include "solvers/liquid/ports.h"
#include "solvers/liquid/fragments.h"
#include "solvers/liquid/spray.h"
#include <stdexcept>

using namespace physika::liquid;

int main() {
  // The third .4-pitch release straddles a parcel boundary. The old
  // layer takes its leading half, with the rest at the upstream face.
  Marker layer{.4f,0,0,.8f,2,0,0,0}, feed{.1f,0,0,.4f,3,0,0,0};
  auto near=[](float a,float b){return std::abs(a-b)<1e-6f;};
  // The remainder would shift from .10 to .05. A plane at -.15
  // leaves the initial centre clear, but .05 is inside the .22 skin.
  auto original=layer, incoming=feed;
  if(fillParcel(layer,feed,1,1,.25f) || layer!=original || feed!=incoming)
    throw std::runtime_error("Refill moved a centroid into the wall skin");
  if(!fillParcel(layer,feed,1,1,1) || !near(layer[3],1) || !near(feed[3],.2f) ||
     !near(layer[0],.35f) || !near(feed[0],.05f) || !near(layer[4],2.2f) || feed[4]!=3)
    throw std::runtime_error("Lost flux at an inlet parcel boundary");
  layer[3]=.25f;
  layer[0]=1;
  if(fillParcel(layer,feed,1,1,1)) throw std::runtime_error("Joined a separated inlet parcel");
  layer[0]=.1f;
  layer[4]=-2;
  if(fillParcel(layer,feed,1,1,1)) throw std::runtime_error("Joined a reflected inlet parcel");
  Marker centre{}, corner{.2f,.2f};
  physika::core::Vec3 thin{.001f,.001f,.001f};
  if(crossesDrain(centre,corner,{.19f,.01f,0},thin) ||
     !crossesDrain(centre,corner,{.19f,.19f,0},thin))
    throw std::runtime_error("Diagonal refill must respect only drains on the path");
  Marker downstream{65536,0,0,.5f,1}, upstream{65536.03125f,.03125f,0,.75f,1};
  auto full=downstream, rest=upstream;
  if(!fillParcel(full,rest,1,.2f,1) ||
     !refillCrossesDrain(downstream,full,upstream,rest,{65536.0234375f,.0125f,0},{.015625f,.001f,.001f}))
    throw std::runtime_error("Missed a rounded centroid in a thin drain");

  // A 5 mm gate charge crosses both the dispatch and old ID boundaries.
  constexpr uint32_t lastRow=65535u*128;
  static_assert(liquidGroups(lastRow)[0]==65535 && liquidGroups(lastRow)[1]==1);
  static_assert(liquidGroups(lastRow+1)[0]==1024 && liquidGroups(lastRow+1)[1]==64);
  static_assert(liquidGroups(11520000)[1]==88);
  // The 12.5 mm free impact has a wide empty margin. Its 12,288
  // markers cannot occupy the entire 42 x 42 x 42 tile domain.
  constexpr uint64_t emptyTank=42ull*42*42*512;
  static_assert(Capacity::pressureCells(emptyTank,12288)==12288*8*6);
  static_assert(Capacity::pressureCells(512,4096)==512);
  static_assert(Capacity::hostBytes(emptyTank,12288)<(10ull<<30));
  // Each extra tile of an active discharge reads a float per cell.
  static_assert(Capacity::hostBytes(emptyTank,12288,true)-Capacity::hostBytes(emptyTank,12288)==4*emptyTank);
  // The optional last coarse level must not price out a fine
  // graph and full moment page that each fit the binding.
  if(Capacity::tileRange(256ull<<20)<17*17*30)
    throw std::runtime_error("Unnecessary coarse binding limit");
  auto binding=128ull<<20;
  auto limit=Capacity::markerRange(binding,11);
  if(limit<=markerLimit || limit*48ull+4>binding || (limit+markerBlock)*48ull+4<=binding)
    throw std::runtime_error("Invalid liquid marker binding");
  Capacity support;
  support.extend(Capacity::tileRange(binding),limit,[](uint32_t,uint32_t){return true;});
  support.cover(support.tiles);
  if(support.markers!=limit || support.tiles>Capacity::tileRange(binding) ||
     support.patches>binding)
    throw std::runtime_error("Scratch exceeded a binding");
  Capacity bounded;
  bounded.tiles=1;
  bounded.patches=Capacity::patchCapacity(1);
  bounded.extend(9,limit,[](uint32_t,uint32_t){return true;});
  bounded.cover(9);
  if(bounded.tiles!=9 || bounded.patches!=Capacity::patchCapacity(9))
    throw std::runtime_error("Sparse growth ignored the tank bounds");
  // All 256 tiles used to fit the declared tank. A smaller initial
  // wet set must leave the rest available when the water spreads.
  Capacity spreading;
  spreading.tiles=64;
  spreading.patches=Capacity::patchCapacity(64);
  auto budget=Capacity::gridBytes(256,markerLimit,markerLimit,true);
  spreading.extend(256,limit,[budget](uint32_t tiles,uint32_t markers) {
    return Capacity::gridBytes(tiles,markers,markers,true)+352ull*(markers-markerLimit)<=budget;
  });
  if(spreading.tiles!=256 || spreading.markers<=markerLimit)
    throw std::runtime_error("Lost admissible tiles as a sparse fill spread");
  // Only one child survived a large burst before the halo grew.
  std::vector<uint8_t> retained{7};
  retained.reserve(spreading.markers);
  spreading.cover(256);
  spreading.trim(retained);
  if(retained.capacity()>markerLimit || retained.size()!=1 || retained[0]!=7)
    throw std::runtime_error("Retained rejected births while granting their storage to tiles");
  if(spreading.markers!=markerLimit || spreading.patches!=Capacity::patchCapacity(256))
    throw std::runtime_error("Spent the tile reserve twice");
  ParticleIds births{nullptr,0};
  uint64_t old[]={births.at(0,(1u<<23)-2),births.at(0,(1u<<23)-1),births.at(0,11519999)};
  if(old[0]!=(1u<<23)-1 || old[1]==old[2] || old[1]==births.at(1,0) ||
     old[2]==births.at(1,11519999) || ParticleIds{old,3}.at(5,2)!=old[2])
    throw std::runtime_error("Large liquid birth key collision");

  // Local quadrature stays centred for full and truncated blocks.
  for(uint32_t nx : {4,5}) {
    physika::core::Vec3 sum[3][2][2]{};
    int moved=0;
    for(uint32_t i=0;i<nx*3*4;++i) {
      auto d=stratum({nx,3,4},i,{.05f,.05f,.05f},{.25f,.25f,.25f},{.5f,.5f,.5f});
      if(d!=stratum({nx,3,4},i,{.05f,.05f,.05f},{.25f,.25f,.25f},{.5f,.5f,.5f})) throw std::runtime_error("Unstable seed");
      moved+=d!=physika::core::Vec3{};
      for(int a=0;a<3;++a) {
        if(std::abs(d[a])>.18f) throw std::runtime_error("Seed escaped stratum");
        sum[i/24][(i/4%3)/2][i%4/2][a]+=d[a];
      }
    }
    if(!moved) throw std::runtime_error("Regular lattice");
    for(auto &plane:sum) for(auto &row:plane) for(auto &c:row)
      for(auto x:c) if(std::abs(x)>1.e-6f) throw std::runtime_error("Moved seed centroid");
  }
  for(uint32_t i=0;i<6*8*4;++i) {
    auto sample=[](uint32_t n){ return stratum({6,8,4},n,{.05f,.05f,.05f},{.25f,.25f,.25f},{.5f,.5f,.5f}); };
    auto d=sample(i);
    uint32_t stride=1;
    for(int a=2;a>=0;--a) {
      auto n=std::array<uint32_t,3>{6,8,4}[a], j=i/stride%n;
      if(d[a]!=-sample(i^stride)[a]) throw std::runtime_error("Moved line centroid");
      auto opposite=sample(i-j*stride+(n-1-j)*stride);
      opposite[a]*=-1;
      if(d!=opposite) throw std::runtime_error("Asymmetric seed");
      stride*=n;
    }
  }
  // The same block must integrate all eight trilinear hat functions.
  // Keeping only its centroid would still let mixed moments seed flow.
  for(unsigned corner=0;corner<8;++corner) {
    double fill=0;
    for(unsigned i=0;i<8;++i) {
      unsigned index=(i&1)+4*((i>>1)&1)+16*(i>>2);
      auto d=stratum({4,4,4},index,{.05f,.05f,.05f},{.25f,.25f,.25f},{.5f,.5f,.5f});
      double weight=1;
      for(int a=0;a<3;++a) {
        double x=.5*((i>>(2-a)&1)+.5+d[a]);
        weight*=(corner>>a&1) ? x:1-x;
      }
      fill+=weight;
    }
    if(std::abs(fill-1)>1.e-6) throw std::runtime_error("Nonuniform seed deposit");
  }
  // A tank floor halfway between nodes puts the first marker at
  // -.25 cells. Every interior node must still receive a full cell.
  // Odd rows also need the shifted pairs, with one unmatched end.
  auto deposit=[](std::array<uint32_t,3> count,physika::core::Vec3 first) {
    double volume=0;
    for(unsigned i=0;i<count[0]*count[1]*count[2];++i) {
      auto d=stratum(count,i,{.05f,.05f,.05f},first,{.5f,.5f,.5f});
      double weight=1;
      unsigned index=i;
      for(int a=2;a>=0;--a) {
        double x=first[a]+.5*(index%count[a]+d[a]);
        weight*=std::max(0.,1.-std::abs(x-1));
        index/=count[a];
      }
      volume+=weight;
    }
    if(std::abs(volume-8)>1.e-6) throw std::runtime_error("Uneven fill in aligned tank");
  };
  deposit({8,8,8},{-.25f,-.25f,-.25f});
  deposit({7,4,4},{-.25f,.25f,.25f});
  // A rounded pitch one ULP from half a cell leaves every
  // sample envelope in the same span.
  auto rounded=[](uint32_t x) {
    return stratum({7,4,4},16*x,{.05f,.05f,.05f},{-.25f,.25f,.25f},{std::nextafter(.5f,1.f),.5f,.5f});
  };
  if(rounded(0)[0]!=0 || rounded(1)[0]!=-rounded(2)[0]) throw std::runtime_error("Rounded pitch unpaired");
  // The phase must not move the pair at 1.31 and 1.71 apart
  // across the knot at 2 on a noncommensurate lattice.
  auto irregular=[](uint32_t x) {
    return stratum({9,4,4},16*x,{.05f,.05f,.05f},{-.29f,.25f,.25f},{.4f,.5f,.5f});
  };
  if(irregular(4)[0]!=-irregular(5)[0]) throw std::runtime_error("Moved straddling centroid");
  // A jittered pair could straddle the knot at x=1 even though
  // its nominal samples are at 1.01 and 1.51.
  auto nearKnot=[](uint32_t x) {
    return stratum({8,4,4},16*x,{.05f,.05f,.05f},{.01f,.25f,.25f},{.5f,.5f,.5f});
  };
  if(nearKnot(2)[1]==nearKnot(3)[1]) throw std::runtime_error("Coupled unlike stencils");
  // All five samples hash to the same bucket. Across the origin,
  // two half-cell volumes make bulk. The remote pair is supported
  // by the incoming marker even though it has less than one cell.
  std::vector<Marker> samples{{-.25f,0,0,4},{.25f,0,0,4},{4,0,0,1},{8,0,0,1},{8.5f,0,0,1}};
  separate_fragments(samples,1,.01f,4,1000,0,{});
  for(size_t i=0;i<samples.size();++i)
    if(samples[i][7]!=(i==2 ? -.01f : 0.f))
      throw std::runtime_error("Incorrect isolated fragment");
  // Only the centre pair straddles the wall. Visible neighbours
  // still share support transitively, regardless of seed order.
  for(bool reverse:{false,true}) {
    std::vector<Marker> tips{{-1.4f,0,0,1},{-.6f,0,0,1},{.2f,0,0,1},{1,0,0,1},{1.8f,0,0,1}};
    if(reverse) std::reverse(tips.begin(),tips.end());
    std::vector<uint8_t> support(tips.size());
    support[reverse ? 0:4]=64;
    std::vector<uint32_t> mask;
    separate_fragments(tips,1,.01f,tips.size(),1000,9.81f,support,nullptr,{},std::vector<float>(5),
      [&](const auto &pairs) {
        mask.clear();
        for(auto pair:pairs) mask.push_back(tips[pair[0]][0]*tips[pair[1]][0]<0);
        return mask.data();
      });
    for(auto &p:tips) if((p[0]<0)!=(p[7]<0))
      throw std::runtime_error("Lost or bridged support across a divider");
  }
  // Across worker boundaries the same clear link can be part of a
  // detached pair or a chain back to a wall. Only the latter stays bulk.
  for(unsigned workers:{1u,4u}) {
    constexpr int n=32768;
    std::vector<Marker> rows(2*n+2);
    rows[0]={0,0,0,1};
    rows[1]={9,0,0,1};
    rows[n]={.8f,0,0,1};
    rows[n+1]={9.8f,0,0,1};
    rows[2*n]={10.4f,0,0,1};
    rows[2*n+1]={1.4f,0,0,1};
    std::vector<uint8_t> walls(rows.size());
    walls[0]=64;
    separate_fragments(rows,1,.01f,rows.size(),1000,9.81f,walls,nullptr,{},{},{},workers);
    for(auto &row:rows) if(row[3] && (row[0]>5)!=(row[7]<0))
      throw std::runtime_error("A local link changed support across a worker boundary");
  }
  // A touched spray row has no pressure support to give its neighbour.
  std::vector<Marker> brushed{{0,0,0,1,0,0,0,.1f},{.1f,0,0,1}};
  separate_fragments(brushed,1,.01f,2,1000,9.81f,{64,0});
  if(brushed[1][7]!=-.01f) throw std::runtime_error("Spray supported an isolated fragment");
  // A settled half cell seeds pressure, including expired fragments.
  // An isolated splash, a neighbouring cloud in flight and air do not.
  std::vector<Marker> rain;
  std::vector<uint8_t> supportRows;
  for(int i=0;i<16;i++) {
    rain.push_back({.01f*(i%4),.01f*(i/4),.22f,.25f,float(i),1,0,i%2 ? -.3f:.2f});
    supportRows.push_back(64);
  }
  rain.push_back({1,0,.22f,3.99f,1,0,0,.1f});
  supportRows.push_back(64);
  supportRows.resize(19);
  rain.push_back({1,0,.22f,1.f,0,0,-2,.1f}); // not in contact
  rain.push_back({1,0,.22f,-2.f,0,0,0,.1f}); // bubble area
  auto expectedRain=rain;
  for(int i=0;i<16;i++) expectedRain[i][7]=0;
  separate_fragments(rain,1,.01f,rain.size(),1000,9.81f,supportRows);
  if (rain!=expectedRain) throw std::runtime_error("Settled spray did not seed a dry pool");
  // An exact positive midpoint goes to the lower pressure centre.
  std::vector<Marker> seam{{.5f,0,0,2,0,0,0,1},{1,0,0,2,0,0,0,1}};
  auto beforeSeam=seam;
  separate_fragments(seam,1,.01f,seam.size(),1000,9.81f,{64,64});
  if(seam!=beforeSeam) throw std::runtime_error("Rounded up a dry half-cell tie");
  seam[0][0]=.035f;
  seam[1][0]=.04f;
  beforeSeam=seam;
  separate_fragments(seam,.01f,.01f,seam.size(),1000,9.81f,{64,64});
  if(seam!=beforeSeam) throw std::runtime_error("Misplaced a float-grid midpoint");
  seam[0][0]=std::nextafter(-.5f,0.f);
  seam[1][0]=0;
  separate_fragments(seam,1,.01f,seam.size(),1000,9.81f,{64,64});
  if(seam[0][7] || seam[1][7]) throw std::runtime_error("Lost a negative half-cell neighbour");
  std::vector<Marker> split{{0,0,0,4,0,0,0,.1f},{1,0,0,8,0,0,0,.1f},{0,0,1,8,0,0,0,.1f}};
  separate_fragments(split,1,.01f,split.size(),1000,9.81f,{64|2,1,0});
  if(split[0][7] || !split[1][7] || split[2][7])
    throw std::runtime_error("A landed sheet crossed a sealed face or lost a full layer");
  // A plate through x=0 hides the shared pressure centre on both
  // sides. The centre byte of the usual transfer stencil marks
  // the high x corners invisible on the left and the low ones
  // invisible on the right.
  std::vector<Marker> sides{{-.22f,0,0,2,0,0,0,.1f},{.22f,0,0,2,0,0,0,.1f}};
  separate_fragments(sides,1,.01f,2,1000,9.81f,{64|3,64|3},nullptr,{0xaa,0x55});
  if(!sides[0][7] || !sides[1][7])
    throw std::runtime_error("Landings shared a pressure centre through a plate");
  sides.push_back(sides.front());
  separate_fragments(sides,1,.01f,3,1000,9.81f,{64|3,64|3,64|3},nullptr,{0xaa,0x55,0xaa});
  if(sides[0][7] || !sides[1][7] || sides[2][7])
    throw std::runtime_error("Lost landings with a common visible pressure centre");
  sides[0][7]=sides[2][7]=.1f;
  sides.push_back({-1,.55f,0,8,0,0,0,.1f});
  separate_fragments(sides,1,.01f,4,1000,9.81f,{67,67,67,0},nullptr,{0xaa,0x55,0xaa,0});
  if(sides[3][7]) throw std::runtime_error("Lost a full layer parallel to a plate");
  // The same isolated 15.6 mm component is stable in still air in
  // zero g, over the falling limit on Earth and over We=12 at 7 m/s.
  // Individual markers keep their mass, lever arm and momentum exactly.
  auto cloud=[](int n,float speed,float gravity,bool detached) {
    std::vector<Marker> drops;
    for(int i=0;i<n;++i)
      drops.push_back({.005f*(i%4),.005f*(i/4%4),.005f*(i/16),1,speed,i%2 ? .1f:-.1f});
    auto input=drops;
    std::vector<uint8_t> support(n);
    support.back()=64;
    separate_fragments(drops,.01f,.002f,n,1000,gravity,support);
    if(drops!=input) throw std::runtime_error("Wall-supported strip detached");
    separate_fragments(drops,.01f,.002f,n,1000,gravity,{});
    if(detached) for(auto &p:input) p[7]=-.002f;
    if(drops!=input) throw std::runtime_error("Fragment ownership or momentum");
  };
  cloud(16,6,0,false);
  cloud(16,7,0,true);
  cloud(16,3,9.81f,true);
  cloud(64,7,9.81f,false);
  // Rotation and uniform translation cannot create a stretching
  // neck. A separating pair has nonzero dilation in any such frame.
  for(float dv:{-1.f,0.f,1.f}) {
    std::vector<Marker> pair{{0,0,0,1,3,4,0},{.005f+.002f*dv,.004f,0,1,3+dv,6,0}};
    std::vector<uint32_t> release;
    separate_fragments(pair,.01f,.002f,2,1000,9.81f,{},&release);
    if(release.size()!=(dv>0 ? 2u:0u)) throw std::runtime_error("Spurious pinch");
  }
  // The same falling velocity gathered one ulp apart cannot fund a
  // satellite. A resolved extension in the same frame still can.
  for(float vz:{std::nextafter(-.1635f,0.f),-.1634f}) {
    std::vector<Marker> pair{{0,0,1,1,0,0,-.1635f},{0,0,1.025f,1,0,0,vz}};
    std::vector<uint32_t> release;
    separate_fragments(pair,.05f,1.f/60,2,1000,9.81f,{},&release);
    if(release.size()!=(vz>-.16345f ? 2u:0u)) throw std::runtime_error("Free-fall pinch");
  }
  // An expanding overfilled packet needs pressure relief, not
  // recoil. Keep all original velocities through the handoff.
  {
    std::vector<Marker> packet;
    for(int i=0;i<32;++i) {
      float x=i&1 ? .025f:-.025f, y=i&2 ? .025f:-.025f, z=i&4 ? .025f:-.025f;
      packet.push_back({x,y,z,1,x,y,z});
    }
    std::vector<uint32_t> release;
    separate_fragments(packet,.1f,1.f/48,32,1000,9.81f,{},&release);
    if(!release.empty()) throw std::runtime_error("Compressed packet recoiled");
  }
  // Account for both the new interfaces and the two recoil energies.
  float inv=std::sqrt(9810/.072f);
  for(float h : {.0005f,.01f,.02f}) for(float draw : {.01f,.25f,.5f,.99f}) {
    auto [q,speed]=retract(1,h,1000,inv,draw,1e-9f);
    if(!(q>0 && q<1 && speed>0)) throw std::runtime_error("No capillary recoil");
    if(h<.001f && !(q>.026f && q<.061f)) throw std::runtime_error("Satellite size");
    if(h==.01f && std::max(q,1-q)*.02984155f*std::pow(h*inv,3)>1) throw std::runtime_error("Supercritical lobe");
    float a=sprayRadius(1,h,inv)/std::cbrt(3*9.02f/4);
    float initial=2*.072f/(1000*a);
    float final=.5f*q*(1-q)*speed*speed+3*.072f/1000*
      (q/sprayRadius(q,h,inv)+(1-q)/sprayRadius(1-q,h,inv));
    if(std::abs(initial-final)>1e-6f) throw std::runtime_error("Unfunded recoil");
  }
  // Immediately across the one-drop ceiling, neither end can
  // vanish even at the extremes of the neck draw.
  for(float draw : {0.f,1.f}) {
    float h=std::cbrt(1.00001f/.02984155f)/inv;
    auto [q,speed]=retract(1,h,1000,inv,draw,1.e-9f);
    if(!(q>=.25f && q<=.75f && std::isfinite(speed))) throw std::runtime_error("Singular recoil");
  }
  // The shared patch can be narrower than the combined uncertainty of
  // two reconstructed endpoints and still have positive represented area.
  for(float speed : {-1.f,1.f}) {
    std::vector<Source> tiles;
    for(float x : {-.5f,.5f})
      tiles.push_back({{x,65536,0},{1,.015625f,1},{speed,0,0},"REFILL"});
    double area=0;
    ports(tiles,[&](const Source &b,int axis,Section section) {
      if(axis!=0 || section.center[0]!=-speed)
        throw std::runtime_error("Wrong upstream patch");
      area+=b.size[1]*b.size[2];
    });
    if(area!=.015625) throw std::runtime_error("Shared face changed inlet flux");
    tiles[speed>0 ? 1 : 0].size[1]=.03125f;
    area=0;
    ports(tiles,[&](const Source &b,int,Section) { area+=b.size[1]*b.size[2]; });
    if(area!=.03125) throw std::runtime_error("Missing exposed strips");
  }
  // A tall, narrow, nearly horizontal inlet can contract uphill.
  // Check both edges against the head prescribed at the inlet.
  for(float z : {-.47f,.47f}) {
    Marker m={0,0,z,1,.234f,0,-.0235f,0};
    double initial=m[4]*m[4]+m[6]*m[6];
    flight(m,{0,0,z},{{},.056f},{0,0,-9.81f},.03125f);
    double end=m[4]*m[4]+m[6]*m[6]+2*9.81*(m[2]-z);
    if(!(std::abs(initial-end)<1.e-6)) throw std::runtime_error("Inlet head changed");
  }
}
