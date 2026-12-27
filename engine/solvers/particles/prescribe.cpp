// SPDX-License-Identifier: MIT OR Apache-2.0
#include "particle_prescribe.cpp"
#include "particle_prescribe.h"
#include "prescribe.h"
#include <cstring>

namespace physika::particles {
void prescribe(gpu::Device *device,Pose pose,const Key &a,const Key &b,Points &p,Points &v) {
  auto n=pose.count;
  if(!device) {
    GlobalParams_0 g{{(uint32_t*)&pose,sizeof(pose)/4},
      {(float*)a.targets.data(),3*a.targets.size()},{(float*)a.velocities.data(),3*a.velocities.size()},
      {(float*)b.targets.data(),3*b.targets.size()},{(float*)b.velocities.data(),3*b.velocities.size()},
      {(float*)p.data(),3*n},{(float*)v.data(),3*n}};
    ComputeVaryingInput range{};
    range.endGroupID={(n+127)/128,1,1};
    particle_prescribe(&range,nullptr,&g);
    return;
  }
  auto &d=*device;
  d.warm({"particle_prescribe",gpu::embedded::particle_prescribe,{128,1,1},7});
  std::vector<std::unique_ptr<gpu::Buffer>> inputs;
  auto upload=[&](const void *data,size_t bytes) {
    auto &buf=inputs.emplace_back(d.allocate({std::max<size_t>(4,bytes),gpu::Memory::upload}));
    if(bytes) std::memcpy(buf->mapped(),data,bytes);
    return buf->view();
  };
  auto points=[&](const Points &rows) { return upload(rows.data(),12*rows.size()); };
  auto bytes=12ull*n;
  auto outP=d.allocate({bytes}),outV=d.allocate({bytes});
  auto readP=d.allocate({bytes,gpu::Memory::readback}),readV=d.allocate({bytes,gpu::Memory::readback});
  gpu::Pages pages{{},points(a.targets),points(a.velocities),points(b.targets),points(b.velocities),
                   outP->view(),outV->view()};
  gpu::Chunks chunks;
  auto width=128*std::min(2048u,d.limits().groups[0]);
  for(pose.base=0;pose.base<n;pose.base+=width) {
    auto count=std::min(width,n-pose.base);
    pages[0]=upload(&pose,sizeof(pose));
    chunks.push_back({"particle pose",count,{gpu::Dispatch{"particle_prescribe",{(count+127)/128,1,1},pages}}});
  }
  chunks.push_back({"particle publish",n,{gpu::Barrier{},gpu::Copy{outP->view(),readP->view()},
                    gpu::Copy{outV->view(),readV->view()},gpu::Barrier{}}});
  d.wait(d.executor().run(chunks,d.completed(),0,{}).signal);
  d.executor().collect();
  std::memcpy(p.data(),readP->mapped(),bytes);
  std::memcpy(v.data(),readV->mapped(),bytes);
}
}
