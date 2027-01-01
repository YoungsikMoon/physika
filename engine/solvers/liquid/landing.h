// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solve.h"
#include "core/frame.h"

namespace physika::liquid {
inline Vec3 difference(Vec3 a, Vec3 b) {
  for(int k=0;k<3;++k) a[k]-=b[k];
  return a;
}

inline float length3(Vec3 a) { return std::hypot(a[0],a[1],a[2]); }

inline Vec3 turn_between(Quat a,Quat b) {
  // Shortest world-space rotation taking a onto b.
  if(a==b) return {};
  Vec3 axis{};
  float dot=a[3]*b[3];
  for(int i=0;i<3;++i) {
    int j=(i+1)%3,k=(i+2)%3;
    axis[i]=a[3]*b[i]-b[3]*a[i]+a[j]*b[k]-a[k]*b[j];
    dot+=a[i]*b[i];
  }
  float s=length3(axis);
  if(s>0) for(auto &x:axis) x*=2*std::atan2(s,std::abs(dot))/std::copysign(s,dot);
  return axis;
}


// Sweep only the difference left after Jolt accepts this rigid step.
// Both endpoints use the receiver mass centre in world coordinates and
// a rotation from the same reference pose as the last marker query.
inline void land(world::Context &ctx,gpu::FrameStorage &device,std::vector<Marker> &markers,
                 const FlowBudget &flows,float h,Balance &balance,Cursor &cursor,
                 const smoke::Feedback &feedback,bool more,std::vector<Affine> *gradients) {
  auto &gpu=*ctx.gpu;
  auto &service=*gpu.colliders;
  // The new sweep can insert fresh IDs anywhere in receiver order.
  // Old solids still start at their predicted poses. A newborn solid
  // has no earlier trajectory, but needs one endpoint overlap test.
  auto &ids=service.receivers();
  std::vector<bool> born;
  if(cursor.receivers!=ids) {
    std::map<Id,size_t> old;
    for(size_t i=0;i<cursor.receivers.size();++i) old.emplace(cursor.receivers[i],i);
    auto previous=std::move(cursor.endpoint);
    cursor.endpoint.assign(ids.size(),Path{});
    cursor.origin.resize(ids.size());
    born.resize(ids.size());
    for(size_t i=0;i<ids.size();++i) {
      auto found=old.find(ids[i]);
      auto &body=cursor.origin[i]=receiver(service,feedback,i);
      if(found==old.end()) {
        born[i]=true;
        auto &p=cursor.endpoint[i];
        p.dx=body.center;
        p.rotation=body.orientation;
        // body.center is the world mass centre. A shard's mesh is
        // relative to the local shape origin, just as it will be on
        // the next substep when response() fills this arm from loads.
        if(!body.retired) {
          auto offset=feedback.local_center(ids[i]);
          for(int a=0;a<3;++a) p.twist[6+a]=offset[a];
        }
      } else cursor.endpoint[i]=previous[found->second];
    }
    cursor.receivers=ids;
  }
  auto &from=cursor.endpoint;
  auto to=from;
  Vec3 lo{INFINITY,INFINITY,INFINITY},hi{-INFINITY,-INFINITY,-INFINITY};
  float distance=0, reach=0;
  for(size_t i=0;i<from.size();++i) {
    auto body=receiver(service,feedback,i);
    auto &p=from[i],&q=to[i];
    // A body can shatter at this boundary. The clearance pass also
    // queries every other receiver when just one mobile body moves.
    if(body.retired) {
      p.retired=q.retired=1;
      continue;
    }
    auto &base=cursor.origin[i];
    if(p.rotation==Quat{}) {
      if(!body.followsDrift()) continue;
      // A fixed group can release at this very boundary.
      p.rotation=base.orientation;
      p.dx=base.center;
      p.turn={};
    }
    if(body.orientation==Quat{}) continue;
    q.rotation=p.rotation;
    q.turn=turn_between(q.rotation,body.orientation);
    q.dx=body.center;
    for(int a=0;a<3;++a) {
      q.twist[a]=body.linear[a];
      q.twist[a+3]=body.angular[a];
    }
    float radius=std::max(body.radius,base.radius);
    float travel=length3(difference(q.dx,p.dx))+radius*length3(difference(q.turn,p.turn));
    float offset=std::max(length3(difference(q.dx,base.center)),length3(difference(p.dx,base.center)))+
                 radius*(length3(turn_between(base.orientation,p.rotation))+
                         std::max(length3(p.turn),length3(q.turn)));
    reach=std::max(reach,offset);
    if(!born.empty() && born[i]) travel=.22f*h;
    if(travel==0) continue;
    distance=std::max(distance,travel);
    for(int a=0;a<3;++a) {
      lo[a]=std::min(lo[a],std::min(p.dx[a],q.dx[a])-radius-h);
      hi[a]=std::max(hi[a],std::max(p.dx[a],q.dx[a])+radius+h);
    }
  }
  if(distance==0) return;
  if(!(distance/h<=256)) throw Error("liquid.interval","Rigid contact correction exceeds the sweep budget",
                                    "Reduce body travel per frame or increase voxel width.");
  // Only the union of moved wall bounds can gain contacts. Collect rows
  // in stable order. Reuse the regular marker sweep at zero elapsed time:
  // resolve the residual displacement, never advect or apply pressure twice.
  std::vector<uint32_t> rows;
  for(uint32_t i=0;i<markers.size();++i) {
    bool hit=true;
    for(int a=0;a<3;++a) hit&=markers[i][a]>=lo[a] && markers[i][a]<=hi[a];
    if(hit) rows.push_back(i);
  }
  uint32_t n=uint32_t(rows.size());
  if(!n) return;
  device.begin_frame();
  std::vector<std::unique_ptr<Buffer>> buffers;
  auto alloc=[&](size_t bytes,Memory m=Memory::device)->Buffer&{
    return *buffers.emplace_back(device.allocate({bytes,m}));
  };
  auto &chunks=gpu.step.chunks;
  auto upload=[&](size_t bytes,Page target) {
    auto &data=alloc(bytes,Memory::upload);
    chunks.push_back({"liquid.upload",1,{Copy{data.view(),target},Barrier{}}});
    return data.mapped();
  };
  Pages pages(30,alloc(16).view());
  pages[3]=alloc(n*12).view();
  pages[4]=alloc(n*32).view();
  pages[14]=alloc(n*12).view();
  pages[22]=alloc(n*12).view();
  pages[28]=alloc(std::max(size_t(1),flows.boxes.size())*sizeof(FlowBox)).view();
  if(!flows.boxes.empty()) std::memcpy(upload(pages[28].bytes,pages[28]),flows.boxes.data(),pages[28].bytes);
  auto data=static_cast<Marker*>(upload(n*32,pages[4]));
  auto positions=static_cast<float*>(upload(n*12,pages[3]));
  std::memset(upload(n*12,pages[22]),0,n*12);
  for(uint32_t j=0;j<n;++j) {
    // Both destinations are upload memory. Read only the host marker.
    const auto &marker=markers[rows[j]];
    data[j]=marker;
    std::copy_n(marker.data(),3,positions+3*j);
  }
  int steps=std::max(1,int(std::ceil(distance/(.22f*h))));
  auto bytes=from.size()*sizeof(Path);
  auto correction=alloc(bytes).view();
  // project() fences the pose upload on each sample.
  auto &staging=alloc(bytes,Memory::upload);
  struct Reset {
    const world::Colliders &service;
    ~Reset(){ service.correction({},0); }
  } reset{service};
  contacts(gpu.step,service,gpu.flush,alloc,h,flows,n,pages,0,steps,false,[&](int j,float) {
    auto sample=static_cast<Path*>(staging.mapped());
    float t=float(j)/steps;
    for(size_t i=0;i<from.size();++i) {
      sample[i]=to[i];
      for(int a=0;a<3;++a) {
        sample[i].dx[a]=(1-t)*from[i].dx[a]+t*to[i].dx[a];
        sample[i].turn[a]=(1-t)*from[i].turn[a]+t*to[i].turn[a];
      }
    }
    chunks.push_back({"liquid.upload",1,{Copy{staging.view(),correction},Barrier{}}});
    service.correction(correction,reach);
    return float(feedback.boundary+!more)/feedback.substeps;
  });
  auto &out=alloc(32*n,Memory::readback);
  chunks.push_back({"liquid.output",n,{Copy{pages[4],out.view()},Barrier{}}});
  gpu.flush();
  auto result=static_cast<const Marker*>(out.mapped());
  bool lost=false;
  for(uint32_t j=0;j<n;++j) {
    if(result[j][3]==0) {
      balance.removed(result[j]);
      lost=true;
    }
    markers[rows[j]]=result[j];
  }
  if(lost) {
    size_t kept=0;
    for(size_t i=0;i<markers.size();++i) if(markers[i][3]!=0) {
      markers[kept]=markers[i];
      cursor.rows[kept]=cursor.rows[i];
      cursor.gas[kept]=cursor.gas[i];
      if(gradients) (*gradients)[kept]=(*gradients)[i];
      ++kept;
    }
    markers.resize(kept);
    cursor.rows.resize(kept);
    cursor.gas.resize(kept);
    if(gradients) gradients->resize(kept);
  }
}
}
