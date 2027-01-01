// SPDX-License-Identifier: MIT OR Apache-2.0
#include "joint.h"
#include "capacity.h"
#include "liquid_pressure.h"
#include <cstring>

namespace physika::liquid {
gpu::Kernel liquidPressure() {
  return {"liquid_pressure",gpu::embedded::liquid_pressure,{128,1,1},17};
}

// One sparse row per occupied cell. Distance limits participate in the
// fine product only. They have no spatial position or coarse parent.
struct Joint::Graph {
  static constexpr uint32_t none=core::absent;
  struct Node {
    uint32_t peer[6]{};
    float w[6]{};
    float vent=0;
    uint32_t parent=none;
  };
  using Children=std::array<uint32_t,8>;
  struct Range { uint32_t start,count; };
  std::vector<Node> g;
  std::vector<Children> children;
  std::vector<Range> levels;
  uint32_t n;
  Graph(const std::vector<Row> &rows,const std::vector<core::Key> &xyz,uint64_t binding):n(uint32_t(rows.size())) {
    if(xyz.size()>n) throw std::logic_error("invalid pressure coordinates");
    g.reserve(n*5ull/4+128);
    g.resize(n);
    levels.push_back({0,n});
    for(uint32_t i=0;i<n;++i) {
      auto &r=rows[i];
      auto &a=g[i];

      for(unsigned k=0;k<r.count();++k) {
        auto j=r.low[k];
        if(xyz.empty()) {
          // A single level also supports non-geometric test graphs.
          auto connect=[](Node &v,uint32_t neighbour,float w) {
            for(int b=0;b<6;++b) if(!v.w[b]) { v.w[b]=w; v.peer[b]=neighbour; return; }
            throw std::logic_error("too many neighbours");
          };
          connect(a,j,r.weight[k]); connect(g[j],i,r.weight[k]);
          continue;
        }
        int side=0;
        for(int b=0;b<3;++b) if(xyz[j][b]!=xyz[i][b]) side=2*b+(xyz[j][b]>xyz[i][b]);
        if(a.w[side] || g[j].w[side^1]) throw std::runtime_error("duplicate directional edge");
        a.w[side]=g[j].w[side^1]=r.weight[k];
        a.peer[side]=j;
        g[j].peer[side^1]=i;
      }
    }
    // Preserve openings smaller than a float ulp of the total
    // diagonal. The fine product sums face differences explicitly.
    for(uint32_t i=0;i<n;++i) {
      double vent=rows[i].diag;
      for(float w:g[i].w) vent-=w;
      g[i].vent=float(std::max(0.,vent));
    }
    std::vector<core::Key> next,previous;
    while(levels.size()<6 && levels.back().count>256 && !xyz.empty()) {
      auto &keys=previous.empty() ? xyz:previous;
      auto begin=uint32_t(g.size());
      auto offset=levels.back().start;
      size_t bins=512;
      while(bins<keys.size()/2) bins*=2;
      std::vector<uint32_t> table(bins,none);
      next.clear();
      for(uint32_t i=0;i<keys.size();++i) {
        auto v=keys[i];
        uint32_t child=0;
        for(int j=0;j<3;++j) { child|=(v[j]&1)<<j; v[j]>>=1; }
        // Grow for sparse domains, where an aggregate can have one child.
        auto hash=[](core::Key p) {return (uint32_t(p[0])*73856093u)^(uint32_t(p[1])*19349663u)^(uint32_t(p[2])*83492791u);};
        if(2*next.size()>=bins) {
          bins*=2;
          table.assign(bins,none);
          for(uint32_t k=0;k<next.size();++k) {
            unsigned j=hash(next[k])&(bins-1);
            while(table[j]!=none) j=(j+1)&(bins-1);
            table[j]=k;
          }
        }
        unsigned j=hash(v)&(bins-1);
        while(table[j]!=none && next[table[j]]!=v) j=(j+1)&(bins-1);
        if(table[j]==none) {
          table[j]=uint32_t(next.size());
          next.push_back(v);
          children.emplace_back().fill(none);
        }
        auto p=begin+table[j];
        if(children[p-n][child]!=none) throw std::runtime_error("duplicate child");
        children[p-n][child]=offset+i;
        g[offset+i].parent=p;
      }
      // On a device at the minimum storage binding size the last
      // level may not fit a completely filled 4096-tile tank.
      if((begin+next.size())*sizeof(Node)>binding) {
        children.resize(begin-n);
        for(size_t i=offset;i<begin;++i) g[i].parent=none;
        break;
      }
      g.resize(begin+next.size());
      levels.push_back({begin,uint32_t(next.size())});
      // For piecewise-constant interpolation R=P transpose. Internal
      // links cancel and parallel links sum in the Galerkin operator.
      for(uint32_t p=begin;p<g.size();++p) {
        auto &a=g[p];
        double vent=0;
        for(uint32_t i:children[p-n]) if(i!=none) {
          auto &f=g[i];
          vent+=f.vent;
          for(int k=0;k<6;++k) if(f.w[k]) {
            auto j=g[f.peer[k]].parent;
            if(j!=p) {
              a.peer[k]=j;
              a.w[k]+=f.w[k];
            }
          }
        }
        a.vent=float(vent);
      }
      previous.swap(next);
    }
  }
};

// Run a mixed-precision correction between double active-set checks.
// Only the wall rows cross the bus during a CG iteration. The mobility
// response and the order of summation are shared with the exact product.
struct Joint::Card {
  using Buffer=gpu::Buffer;
  using Memory=gpu::Memory;
  using Chunks=gpu::Chunks;
  struct Input { float r,q,active,pad; };
  struct Status { float rho,beta,alpha,worst,violation; };
  struct Task { uint32_t op,start,count,water; };
  gpu::Device &device;
  Joint &sys;
  Graph &mesh;
  uint32_t n,m;
  std::vector<std::unique_ptr<Buffer>> storage;
  gpu::Pages pages;
  struct Slice {
    gpu::Page view;
    void *mapped;
  };
  Slice initial,status,answer,read,write;
  Chunks begin,step,finish;
  std::vector<uint32_t> slot;
  std::vector<double> action;

  // Pack like-memory fields into one allocation up to the binding limit.
  // Driver allocation cost otherwise dominates the small tank.
  std::vector<Slice> pack(Memory memory,std::vector<uint64_t> sizes) {
    const auto &limits=device.limits();
    auto align=std::max<uint64_t>(limits.alignment,16);
    auto offset=[&](uint64_t n) { return ((n+align-1)/align)*align; };
    std::vector<Slice> fields;
    for(size_t first=0;first<sizes.size();) {
      auto last=first;
      uint64_t bytes=0;
      while(last<sizes.size()) {
        auto &size=sizes[last];
        size=std::max<uint64_t>(size,4);
        if(offset(bytes)+size>limits.binding_bytes) break;
        bytes=offset(bytes)+size;
        ++last;
      }
      if(last==first) throw std::runtime_error("liquid pressure field exceeds storage range");
      auto &buffer=storage.emplace_back(device.allocate({bytes,memory}));
      auto base=memory==Memory::device ? nullptr:static_cast<char*>(buffer->mapped());
      uint64_t pos=0;
      for(;first<last;++first) {
        auto v=buffer->view();
        v.offset+=pos;
        v.bytes=sizes[first];
        fields.push_back({v,base ? base+pos:nullptr});
        pos=offset(pos+v.bytes);
      }
    }
    return fields;
  }
  void run(const Chunks &c) {
    auto &e=device.executor();
    auto r=e.run(c,device.completed(),0,{});
    device.wait(r.signal);
    e.collect();
  }
  explicit Card(gpu::Device &dev,Joint &s,Graph &g):device(dev),sys(s),mesh(g),n(g.n) {
    static_assert(sizeof(Graph::Node)==56);
    std::vector<uint32_t> wall;
    std::vector<uint32_t> map(n,Graph::none);
    for(auto &p:sys.patches) {
      if(map[p.cell]==Graph::none) {
        map[p.cell]=uint32_t(wall.size());
        wall.push_back(p.cell);
      }
      slot.push_back(map[p.cell]);
    }
    m=uint32_t(wall.size());
    action.resize(m);
    auto count=mesh.g.size();
    auto groups=(n+127)/128;
    uint64_t pitch=std::max<uint64_t>(sizeof(Task),device.limits().alignment);
    auto nodes=count*sizeof(Graph::Node);
    auto children=std::max<size_t>(mesh.children.size(),1)*sizeof(Graph::Children);
    auto up=pack(Memory::upload,{pitch*128,nodes,children,4ull*m,sizeof(Input)*n,4ull*m});
    auto down=pack(Memory::readback,{sizeof(Status),4ull*n,4ull*m});
    auto fields=pack(Memory::device,{nodes,children,sizeof(Input)*n,
      4*count,4*count,4*count,4*count,4ull*n,4ull*n,4ull*n,
      8ull*groups,sizeof(Status),4ull*m,4ull*n});
    auto params=up[0];
    initial=up[4]; write=up[5];
    status=down[0]; answer=down[1]; read=down[2];
    pages.emplace_back();
    for(size_t k=0;k<13;++k) pages.push_back(fields[k].view);
    pages.insert(pages.end(),{read.view,write.view,fields[13].view});
    // Upload the geometry once, in the first correction's submission.
    begin.push_back({"pressure.geometry",n,{}});
    auto send=[&](const auto &v,Slice src,uint32_t binding) {
      if(v.empty()) return;
      std::memcpy(src.mapped,v.data(),v.size()*sizeof(v[0]));
      begin[0].commands.emplace_back(gpu::Copy{src.view,pages[binding]});
    };
    send(mesh.g,up[1],1);
    send(mesh.children,up[2],2);
    send(wall,up[3],13);
    size_t used=0;
    auto cmd=[&](Chunks &batch,uint32_t op,uint32_t start,uint32_t size) {
      auto p=params.view;
      if(used+sizeof(Task)>p.bytes) throw std::logic_error("pressure parameter overflow");
      p.bytes=sizeof(Task); p.offset+=used;
      Task t{op,start,size,n};
      std::memcpy(static_cast<char*>(params.mapped)+used,&t,sizeof(t));
      used+=pitch;
      pages[0]=p;
      auto ext=op==10 || op==14 || op==16 ? gpu::Extent{1,1,1}:liquidGroups(size);
      auto &out=batch.back().commands;
      out.emplace_back(gpu::Dispatch{"liquid_pressure",ext,pages});
      out.push_back(gpu::Barrier{});
    };
    begin.push_back({"pressure.start",n,{gpu::Copy{initial.view,pages[3]},gpu::Barrier{}}});
    cmd(begin,0,0,uint32_t(count));
    auto precondition=[&](Chunks &c) {
      cmd(c,1,0,n);
      auto &levels=mesh.levels;
      for(size_t j=1;j<levels.size();++j) {
        cmd(c,2,levels[j-1].start,levels[j-1].count);
        cmd(c,3,levels[j].start,levels[j].count);
      }
      auto last=levels.back();
      for(int k=0;k<6;++k) {
        cmd(c,4,last.start,last.count);
        cmd(c,5,last.start,last.count);
      }
      for(size_t j=levels.size()-1;j--;) {
        cmd(c,6,levels[j].start,levels[j].count);
        cmd(c,8,levels[j].start,levels[j].count);
      }
      cmd(c,9,0,n); cmd(c,10,0,groups); cmd(c,11,0,n);
      if(m) cmd(c,12,0,m);
      c.back().commands.emplace_back(gpu::Copy{pages[12],status.view});
    };
    precondition(begin);
    step.push_back({"pressure.cg",n,{}});
    if(m) cmd(step,17,0,m);
    cmd(step,13,0,n); cmd(step,14,0,groups);
    cmd(step,15,0,n); cmd(step,16,0,groups);
    precondition(step);
    finish.push_back({"pressure.check",n,{gpu::Copy{pages[10],answer.view}}});
  }
  void solve(Field &q,Field &r,Field &ax,const std::vector<unsigned char> &free,Result &result,
             double tolerance,double &predict) {
    auto input=static_cast<Input*>(initial.mapped);
    for(uint32_t i=0;i<n;++i) input[i]={float(r[i]),float(q[i]),float(free[i]),0};
    run(begin);
    if(begin.size()==2) begin.erase(begin.begin());
    auto info=static_cast<Status*>(status.mapped);
    for(uint32_t k=0;k<std::min(n,512u) && info->rho>0;++k) {
      if(m) {
        auto x=static_cast<const float*>(read.mapped);
        auto y=static_cast<float*>(write.mapped);
        std::fill(result.impulse.begin(),result.impulse.end(),Wrench{});
        for(size_t j=0;j<slot.size();++j) {
          auto &p=sys.patches[j];
          add(p,x[slot[j]]*sys.mass,result.impulse[p.receiver]);
        }
        sys.response.apply(result.impulse,result.velocity);
        std::fill(action.begin(),action.end(),0.);
        for(size_t j=0;j<slot.size();++j) {
          auto &p=sys.patches[j];
          action[slot[j]]+=flux(p,result.velocity[p.receiver]);
        }
        std::copy(action.begin(),action.end(),y);
      }
      run(step);
      if(!(info->alpha>0)) break;
      ++result.iterations;
      if(info->worst<=tolerance) break;
      if(info->worst<predict) {
        if(info->violation>info->worst) break;
        predict=.2*info->worst;
      }
    }
    run(finish);
    auto change=static_cast<const float*>(answer.mapped);
    for(uint32_t i=0;i<n;++i) {
      if(!std::isfinite(change[i])) throw std::runtime_error("nonfinite pressure correction");
      q[i]+=change[i];
    }
    // Reconstruct the true flux before the sign test even if the
    // recursively updated residual appeared small.
    sys.multiply(q,ax,result);
    for(uint32_t i=0;i<n;++i) r[i]=sys.rhs[i]+result.discarded[i]-ax[i];
  }
};

Joint::Result Joint::solve(double tolerance,gpu::Device &device,const std::vector<core::Key> &xyz,Fill *fill) {
  size_t n=rhs.size();
  Result result{Field(n),Field(n),Wrenches(response.size()),Wrenches(response.size())};
  if(!n) return result;
  auto &q=result.q;
  Field r(rhs),z(n),d(n),ad(n);
  std::vector<unsigned char> free(n,1);
  // A sealed, prescribed room has a pressure null space. Remove only
  // incompatible compression. Net outflow can open a zero-pressure gap.
  std::vector<uint32_t> parent(n);
  auto root=[&](uint32_t i) {
    while(parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; }
    return i;
  };
  for(uint32_t i=0;i<n;++i) {
    auto &a=rows[i];
    parent[i]=i;
    for(uint32_t k=0;k<a.count();++k) {
      auto u=root(i),v=root(a.low[k]);
      parent[std::max(u,v)]=std::min(u,v);
    }
  }
  // Local exchanges leave a net fill error. A donor under a moving
  // hull may have no straight line to air. Use the same connected
  // regions as the pressure null space so the flux can turn corners.
  // Do not borrow capacity from a different pool or a sealed chamber.
  if(fill) {
    auto &volume=fill->volume;
    if(volume.size()!=cells || fill->outlet.size()!=cells) throw std::logic_error("liquid fill row count");
    for(uint32_t i=0;i<cells;++i) {
      auto j=parent[i]=root(i);
      z[j]+=volume[i];
      d[j]+=std::max(0.,volume[i]);
      if(air[i]) ad[j]+=fill->outlet[i];
    }
    // Deficits cancel an equal amount of compression. Share the
    // remainder among the donors in proportion to their compression.
    // Bound travel to one cell per donor and per outlet per step.
    for(uint32_t i=0;i<cells;++i) {
      auto j=parent[i];
      // A narrow opening also throttles the relaxation rate. A full
      // opening can pass the entire demand up to the travel bound.
      double request=fill->speed*std::max(0.,z[j])*std::min(1.,ad[j]);
      double flux=std::min(request,fill->limit*ad[j]);
      volume[i]=volume[i]>0 ? std::min(fill->limit,volume[i]*(flux/d[j])):0.;
      r[i]=rhs[i]+=volume[i];
    }
    // Inlet volume is supplied this interval, independently of existing
    // compression. The row balance and the measured divergence both need
    // Q/h² = weight * (h/2)^3 / (dt h²). A sealed component has no sink.
    if(fill->ports) for(auto &port:*fill->ports) if(port.row!=core::absent) {
      auto i=port.row;
      port.sealed=ad[parent[i]]==0;
      if(port.sealed) continue;
      double speed=(port.weight-port.blocked)*.125*fill->limit;
      volume[i]+=speed;
      r[i]=rhs[i]+=speed;
    }
    std::fill(z.begin(),z.end(),0.);
    std::fill(d.begin(),d.end(),0.);
    std::fill(ad.begin(),ad.end(),0.);
  }
  for(uint32_t i=0;i<n;++i) {
    auto j=parent[i]=root(i);
    z[j]+=rhs[i]; d[j]+=1;
    if(air[i]) ad[j]=1;
  }
  for(size_t i=0;i<n;++i) if(parent[i]==i) z[i]=ad[i] ? 0:z[i]/d[i];
  // Two sealed rooms can share a piston. Compression on one side
  // can move it, equal compression on both sides cannot. Find the
  // least squared remaining compression over feasible rigid motion.
  // At its minimum the positive part is a pressure null vector.
  std::vector<Patch> sealed;
  for(auto p:patches) if(!ad[parent[p.cell]]) {
    p.cell=parent[p.cell];
    sealed.push_back(p);
  }
  if(!sealed.empty()) {
    std::vector<uint32_t> rooms;
    for(auto &p:sealed) if(!ad[p.cell]) {
      rooms.push_back(p.cell);
      ad[p.cell]=1;
    }
    if(limits && sealed.size()>limits) {
      // Scale the multiplier update by the compliance in each rope
      // direction relative to the room means. Otherwise a ten times
      // shorter arm takes a hundred times as many dual iterations.
      std::stable_sort(sealed.begin(),sealed.end(),[](auto &a,auto &b){return a.cell<b.cell;});
      double mean=0;
      for(size_t i=0;i<sealed.size();) {
        auto j=sealed[i].cell;
        std::fill(result.impulse.begin(),result.impulse.end(),Wrench{});
        do {
          const auto &p=sealed[i++];
          add(p,1,result.impulse[p.receiver]);
        } while(i<sealed.size() && sealed[i].cell==j);
        response.apply(result.impulse,result.velocity);
        double work=0;
        for(size_t a=0;a<response.size();++a) for(int k=0;k<6;++k)
          work+=result.impulse[a][k]*result.velocity[a][k];
        if(j<cells) mean=std::max(mean,work/d[j]);
        else if(work>0 && mean>0) {
          d[j]=work/mean;
          z[j]/=d[j];
        }
      }
    }
    // Conjugate descent on room averages. Restart at a change of
    // wet set. The full squared length bounds curvature across a
    // switch so the step cannot overshoot a newly closing room.
    auto compatible=[&]() {
      Field prior(rooms.size());
      double length=0;
      for(unsigned k=0;;++k) {
        double compression=0;
        for(auto i:rooms) {
          ad[i]=0;
          compression=std::max(compression,i<cells ? z[i]:z[i]*d[i]);
        }
        if(compression<=1.e-3*tolerance) {
          for(auto i:rooms) z[i]=std::min(0.,z[i]);
          break;
        }
        std::fill(result.impulse.begin(),result.impulse.end(),Wrench{});
        for(auto &p:sealed) add(p,std::max(0.,z[p.cell]),result.impulse[p.receiver]);
        response.apply(result.impulse,result.velocity);
        for(auto &p:sealed) ad[p.cell]+=flux(p,result.velocity[p.receiver]);
        // Test the unmodified gradient before conjugation. Dividing
        // cancellation noise by a tiny norm destroys the room means.
        double gradient=0,scale=0;
        for(auto i:rooms) {
          double term=std::max(0.,z[i])*ad[i];
          gradient+=term;
          scale+=std::abs(term);
        }
        if(gradient<=64*std::numeric_limits<double>::epsilon()*scale) break;
        double overlap=0;
        for(size_t t=0;t<rooms.size();++t) if(z[rooms[t]]>0) overlap+=prior[t]*ad[rooms[t]];
        double work=0,norm=0;
        bool limited=false;
        for(size_t t=0;t<rooms.size();++t) {
          auto i=rooms[t];
          double v=ad[i]/d[i]-(length>0 ? overlap/length*prior[t]:0.);
          prior[t]=v;
          work+=std::max(0.,z[i])*v*d[i];
          if(z[i]>0 || v<0) norm+=v*v*d[i];
          limited |= z[i]<=0 && v<0;
        }
        if(!(work>0 && norm>0)) break;
        if(k==512) throw std::runtime_error("sealed room response did not converge");
        bool changed=false;
        length=limited ? 0:norm;
        for(size_t t=0;t<rooms.size();++t) {
          auto &v=z[rooms[t]];
          double step=(work/norm)*prior[t];
          if((v>0)!=(v-step>0)) length=0;
          changed |= v!=v-step;
          v-=step;
        }
        if(!changed) break;
      }
    };
    // A rope has no compressible volume. Enforce its inequality as
    // a hard constraint in the small room compatibility problem.
    // The positive part of the shifted violation is its next dual
    // multiplier. Only the room means can contribute to discarded
    // flux. Most scenes have no closed room touching a taut link.
    Field multiplier(n-cells);
    for(unsigned pass=0;;++pass) {
      compatible();
      double residual=0;
      for(size_t j=cells;j<n;++j) {
        auto &old=multiplier[j-cells];
        double next=std::max(0.,z[j]);
        residual=std::max(residual,std::abs(next-old)*d[j]);
        z[j]+=next-old;
        old=next;
      }
      if(residual<=.01*tolerance) break;
      if(pass==511) throw std::runtime_error("incompatible sealed room and joint limits");
    }
    for(size_t i=cells;i<n;++i) z[i]=std::min(0.,z[i]);
  }
  for(uint32_t i=0;i<n;++i) {
    result.discarded[i]=-std::max(0.,z[parent[i]]);
    r[i]+=result.discarded[i];
    // A negative mean has no unconstrained solution in a sealed
    // component. Start with separating rows at atmospheric pressure.
    if(z[parent[i]]<0 && r[i]<0) free[i]=0;
  }
  if(xyz.size()!=cells && (!xyz.empty() || cells>256))
    throw std::logic_error("missing liquid pressure grid");
  Graph graph(rows,xyz,device.limits().binding_bytes);
  Card card(device,*this,graph);
  // While the wet set is changing, the linear system being solved
  // is temporary. Update its constraints as soon as their sign is
  // resolved relative to the remaining error. The final residual is
  // measured on every row with the full, original tolerance.
  double predict=0.;
  for(double v:r) predict=std::max(predict,std::abs(v));
  for(unsigned block=0;block<128;++block) {
    predict*=.2;
    card.solve(q,r,ad,free,result,tolerance,predict);
    // Test the sign of the constrained multiplier before clipping
    // negative free pressures. Clipping one face changes the rigid
    // velocity at every other face and would release spurious rows.
    for(size_t i=0;i<n;++i) {
      // Release all compressing rows together. Even sub-tolerance fluxes
      // can reinforce each other along a layer of separating fluid.
      free[i]=free[i] ? q[i]>0 : r[i]>0;
      q[i]=std::max(q[i],0.);
    }
    multiply(q,ad,result);
    result.residual=0;
    for(size_t i=0;i<n;++i) {
      r[i]=rhs[i]+result.discarded[i]-ad[i];
      if(!std::isfinite(r[i]+q[i])) throw std::runtime_error("nonfinite liquid pressure");
      result.residual=std::max(result.residual,q[i]>0 ? std::abs(r[i]):r[i]);
    }
    if(result.residual<=tolerance) {
      if(limits) {
        // Replay receives only the fluid load. Jolt generates these
        // link impulses itself. Retain their velocity contribution
        // for the independently integrated wall-flux check.
        Wrenches reaction(response.size());
        for(size_t i=0;i<limits;++i) {
          auto &p=patches[i];
          add(p,q[p.cell]*mass,reaction[p.receiver]);
        }
        result.limitVelocity.resize(response.size());
        response.apply(reaction,result.limitVelocity);
        for(size_t i=0;i<reaction.size();++i) for(int a=0;a<6;++a)
          result.impulse[i][a]-=reaction[i][a];
        q.resize(cells);
        result.discarded.resize(cells);
      }
      return result;
    }
  }
  throw std::runtime_error("joint liquid pressure did not converge");
}
} // namespace physika::liquid
