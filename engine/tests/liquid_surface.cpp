// SPDX-License-Identifier: MIT OR Apache-2.0
// Standalone. From the repository root:
// c++ -std=c++17 -O2 -pthread -Iengine engine/tests/liquid_surface.cpp -o /tmp/test_liquid_surface
#include "solvers/liquid/surface.cpp"
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef __linux__
#include <sys/resource.h>
#include <unistd.h>
#endif

// Count only the first gather, after the links have been scattered.
static thread_local size_t *allocated=nullptr;
void *operator new(size_t bytes) {
  if(allocated) *allocated+=bytes;
  if(auto p=std::malloc(bytes ? bytes:1)) return p;
  throw std::bad_alloc();
}
void operator delete(void *p) noexcept {std::free(p);}
void operator delete(void *p,size_t) noexcept {std::free(p);}

static bool donorStorage() {
  constexpr int n=65536;
  static_assert(sizeof(Donors::Link)==16,"One 16-byte record per link");
  std::vector<double> xyz(3*n,0.);
  std::vector<Hull> walls;
  Donors donors(walls,xyz.data(),3,1.);
  Donors::List list;
  for(int i=0;i<n;++i) donors.count(list,i);
  donors.allocate();
  for(int i=0;i<n;++i) donors.insert(list,i,double(i));
  int expected=n;
  bool ordered=true;
  size_t bytes=0;
  allocated=&bytes;
  Donors::Chords chords;
  donors.gather(list,{},0,xyz.data(),{},chords,[&](auto p,double w) {
    --expected;
    ordered&=w==expected && p==xyz.data()+3*expected;
  });
  allocated=nullptr;
  std::printf("First gather of %d links allocated %zu bytes\n",n,bytes);
  return ordered && expected==0 && bytes<4096;
}

static bool invalidSample() {
  constexpr int n=1<<18;
  double air[]={0,0,0,-1};
  std::vector<double> xyz(3*n);
  xyz[0]=std::numeric_limits<double>::quiet_NaN();
  std::vector<float> depth(n,-1);
  bool ok=physika_liquid_film_cuts(air,1,xyz.data(),nullptr,n,1.,nullptr,0,depth.data());
  auto untouched=std::count(depth.begin(),depth.end(),-1.f);
  std::printf("Invalid first sample left %td of %d untouched\n",untouched,n);
  // Allow ranges already being processed to finish.
  return !ok && untouched>256 && physika::liquid::helpers==0;
}

// A long gather can start while a short mesh query has every helper.
// Release the last slot during the first range and require the remaining
// work to use it, without depending on the relative speeds of the jobs.
static bool returnedHelper() {
  using namespace physika::liquid;
  if(workerLimit()<2) return true;
  std::promise<void> occupied,release;
  auto ready=occupied.get_future();
  auto finish=release.get_future().share();
  auto mesh=std::async(std::launch::async,[&] {
    queries(2,1,[&](int i,int) {
      if(i==0) occupied.set_value();
      finish.wait();
    },2);
  });
  ready.wait();
  const bool held=helpers==1;
  std::atomic<bool> shared{false};
  std::atomic<int> total{0};
  queries(16,1,[&](int i,int) {
    if(i==0) {
      release.set_value();
      mesh.get();
    } else if(helpers==1) {
      // The slot now belongs to this gather, even if the caller wins
      // every tiny range before the helper is scheduled.
      shared=true;
    }
    total+=i;
  },2);
  std::printf("Gather used returned helper %d, sum %d\n",int(shared.load()),total.load());
  return held && shared && total==120 && helpers==0;
}

static bool threadLimit() {
#ifdef __linux__
  if(geteuid()==0 || physika::liquid::workerLimit()<2) {
    std::puts("Thread limit needs a non-root process with two CPUs");
    return true;
  }
  constexpr int n=8192;
  double air[]={0,0,0,-1};
  std::vector<double> xyz(3*n,.25);
  std::vector<float> reference(n),limited(n);
  auto fit=[&](float *out) {
    return physika_liquid_film_cuts(air,1,xyz.data(),nullptr,n,1.,nullptr,0,out);
  };
  if(!fit(reference.data())) return false;
  // Restrict this process alone. Existing threads may keep working.
  rlimit original;
  if(getrlimit(RLIMIT_NPROC,&original)) return false;
  auto limit=original;
  limit.rlim_cur=0;
  if(setrlimit(RLIMIT_NPROC,&limit)) return false;
  bool ok=fit(limited.data());
  if(setrlimit(RLIMIT_NPROC,&original)) return false;
  std::printf("Fit at thread limit returned %d\n",int(ok));
  return ok && !std::memcmp(reference.data(),limited.data(),n*sizeof(float)) && physika::liquid::helpers==0;
#else
  return true;
#endif
}

// Neither long triangle fits below the other one's plane. Only the
// short parts inside the gather box can meet a chord between samples.
static bool localScreen() {
  double unit[]={0,0,0,20,50,4,1,0,0,0,1,0,0,0,1,-2,
                 0,0,0,0,0,0, 0,-1,0, 0,1,0, -1,0,1, 0,
                 0,0,0,0,0,0, 0,1,0, 0,-1,0, 1,0,1, 0};
  Hull h(unit,0,3);
  Screens s;
  s.build(h,{},1.);
  Point3 a{-.65,0,.65}, b{.65,0,.65}, c{.65,0,-.2};
  bool clear=(s.outside(h,a.data())&s.outside(h,b.data()))!=0;
  std::printf("Clear chord above folded sheet certified %d\n",int(clear));
  if(!clear || h.blocks(a.data(),b.data()) || !h.blocks(a.data(),c.data())) return false;
  // A screen may decline to decide, but can never certify a crossing.
  for(int i=-20;i<=20;++i) for(int j=-20;j<=20;++j) {
    a[2]=i*.05;
    b[2]=j*.05;
    if((s.outside(h,a.data())&s.outside(h,b.data())) && h.blocks(a.data(),b.data())) return false;
  }
  return true;
}

// The eight stencil corners share a single chord from this marker
// through the tetrahedron. Each exact crossing stores one double.
// Measure just the incremental work after the first vertex.
static bool sharedChord() {
  double mesh[]={0,0,0,1,1,1,1,0,0,0,1,0,0,0,1,-4,
                 0,0,0,0,0,0, 0,0,0, 0,1,0, 1,0,0, 0,
                 0,0,0,0,0,0, 0,0,0, 1,0,0, 0,0,1, 0,
                 0,0,0,0,0,0, 0,0,0, 0,0,1, 0,1,0, 0,
                 0,0,0,0,0,0, 1,0,0, 0,1,0, 0,0,1, 0};
  double marker[]={.15,.16,.17,1.,1.,2.,3.};
  constexpr int n=65;
  double xyz[3*n];
  float velocity[3*n];
  for(int i=0;i<n;++i) std::fill_n(xyz+3*i,3,.44+i*.001);
  auto bytes=[&](int count) {
    size_t size=0;
    allocated=&size;
    bool ok=physika_liquid_velocity(marker,1,xyz,count,1.,mesh,5,velocity);
    allocated=nullptr;
    if(!ok) throw std::runtime_error("Cannot sample velocity");
    return size;
  };
  auto first=bytes(1);
  auto extra=bytes(n)-first;
  std::printf("Crossing storage for %d more vertices: %zu bytes\n",n-1,extra);
  return extra<=(n-1)*sizeof(double) &&
         std::all_of(velocity,velocity+3*n,[](float x){return x==0;});
}

// Changes propagate along the shared edges of this strip. Caching
// the last face as clear leaves its near edge behind the sheet.
// Replaying the stale middle projection also moves the first seam
// to the wrong side of the sheet.
static bool sharedEdge() {
  double tank[]={-4,-4,-4,4,4,4};
  double sheet[]={0,0,0,1,2,2,1,0,0,0,1,0,0,0,1,-2,
                  0,0,0,.01,0,0, 0,-1,-1, 0,1,-1, 0,1,1, 0,
                  0,0,0,0,0,0, 0,-1,-1, 0,1,1, 0,-1,1, 0};
  Region region{tank,nullptr,tank,0,1,{},{},{},{}};
  region.load(sheet,3);
  int contact[8];
  std::fill_n(contact,8,-1);
  int faces[]={0,1,3,2,2,3,5,4,4,5,7,6};
  double x[]={-.5,-.2,-.5,.6,0.,.3,.7,.5};
  std::vector<Point3> p(8);
  for(int i=0;i<8;++i) p[i]={x[i],.25*(i/2-1),i%2 ? .2:-.2};
  region.clip(p,faces,3,{},contact);
  std::printf("Shared edge after clipping: %g %g\n",p[4][0],p[5][0]);
  return p[2][0]==x[2] && std::abs(p[3][0]+.01)<1.e-12 &&
         std::abs(p[4][0]-.01)<1.e-12 && std::abs(p[5][0]-.01)<1.e-12;
}

template<class Vertex>
static void boxFaces(double *wall,Vertex vertex) {
  int quads[][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
  int i=0;
  for(auto &q:quads) for(int j:{0,1,2,0,2,3}) {
    int v=q[j];
    auto p=vertex(v&1 ? 1.:-1.,v&2 ? 1.:-1.,v&4 ? 1.:-1.);
    std::copy(p.begin(),p.end(),wall+16*(i/3)+6+3*(i%3));
    ++i;
  }
}

// Grazing the side of a plate is clear. Grazing another component
// beyond it cannot make an actual crossing of the plate clear.
static bool grazingPlate() {
  double wall[25*16]={0,0,0,1,1,1,1,0,0,0,1,0,0,0,1,-24};
  boxFaces(wall+16,[](double x,double y,double z){return Point3{.125*x,y,z};});
  boxFaces(wall+13*16,[](double x,double y,double z){
    return Point3{1+.25*(x-y),.25*(2+x+y),z};
  });
  Hull h(wall,0,25);
  WallPatch patch{h};
  if(!patch.collect({},4,1)) return false;
  bool side=patch.separates({-1,-1,.25},{3,0,0},1);
  bool tip=patch.separates({-1,0,.25},{3,0,0},1);
  std::printf("Plate tangency %d, crossing before tangency %d\n",side,tip);
  return !side && tip;
}

// A marker on the dry side of a plate is in the search bins but
// outside the smoothing stencil. It cannot justify density there.
static bool drySide() {
  double wall[13*16]={4,4,4.625,16,16,.125,1,0,0,0,1,0,0,0,1,-12};
  boxFaces(wall+16,[](double x,double y,double z){return Point3{x,y,z};});
  Hull h(wall,0,13);
  Hull *meshes[]={&h};
  int tile[]={0,0,0,0,0,0,10,10,10};
  float field[1000]{};
  double markers[]={4,4,5.25,7,4,4},amount[]={1,1};
  if(!physika_liquid_row_density(field,10,10,10,markers,amount,2) ||
     !physika_liquid_smooth(field,10,10,10,1) || field[444]<=0 ||
     !physika_liquid_rims(field,10,10,10,markers,amount,2,1,1,meshes,1,tile)) return false;
  std::printf("Dry side %.6f, wet side %.6f\n",field[444],field[445]);
  return field[444]==0 && field[445]>0 && field[744]>0;
}

// Both ends use the complete stencil, including a shallow turn that
// exceeds the old fixed cell tolerance. A lost neighbour invalidates it.
static bool terminalRows() {
  constexpr int n=5;
  float seed[3*n]{},live[3*n]{},spans[9*n]{};
  uint64_t ids[n]={1,2,3,4,5};
  int next[3*n],pool[n]{};
  for (int i=0;i<n;++i) {
    seed[3*i]=.5f*i;
    live[3*i]=2.6f*i;
  }
  live[3*(n-1)+2]=.16f;
  if (!physika_liquid_rows(seed,n,1,next) ||
      !physika_liquid_pool_chords(next,ids,n,ids,live,n,1,pool,spans)) return false;
  for (int i=0;i<n;++i) if (spans[9*i]<1.6f) return false;
  if (!physika_liquid_pool_chords(next,ids,n,ids,live,n-1,1,pool,spans)) return false;
  for (int i=0;i<9*(n-1);++i) if (spans[i]!=0) return false;
  return true;
}

// Changing the raster tile origin must not move the support test. Split
// the interior of a four-cell cube and check mass and all first moments.
static bool depositedMoments() {
  constexpr int side=20, n=8*8*8;
  float field[2][side*side*side]{},chords[9*n]{};
  double xyz[3*n],weights[n];
  for (int tile=0;tile<2;++tile) {
    double coarse[3*n],mass[n];
    float support[n];
    int shape[]={10,10,10};
    for (int i=0;i<n;++i) {
      xyz[3*i]=5+(i>>6)+tile;
      xyz[3*i+1]=5+((i>>3)&7);
      xyz[3*i+2]=5+(i&7);
      weights[i]=1;
      for (int a=0;a<3;++a)
        coarse[3*i+a]=.5*(xyz[3*i+a]+(a==0 ? .25-tile:0));
      mass[i]=.125;
    }
    if (!physika_liquid_backing(shape,coarse,mass,n,support)) return false;
    for (int i=0;i<n;++i) chords[9*i]=chords[9*i+4]=1.5f*support[i];
    if (!physika_liquid_row_density(field[tile],side,side,side,xyz,weights,n,chords,2,2)
        || chords[0]==0 || chords[4]!=chords[0]) return false;
  }
  double mass=0,x=0,y=0,z=0;
  for (int i=0;i<(side-1)*side*side;++i) {
    double w=field[0][i];
    if (w!=field[1][i+side*side]) return false;
    mass+=w;
    x+=w*(i/(side*side));
    y+=w*((i/side)%side);
    z+=w*(i%side);
  }
  return std::abs(mass-n)<1.e-4 && std::abs(x-8.5*n)<.001 &&
         std::abs(y-8.5*n)<.001 && std::abs(z-8.5*n)<.001;
}

int main() {
  bool memory=donorStorage(),invalid=invalidSample(),threads=threadLimit();
  return terminalRows() && depositedMoments() && grazingPlate() && drySide() && sharedChord() && sharedEdge() && localScreen() && memory && invalid && threads && returnedHelper() ? 0:1;
}
