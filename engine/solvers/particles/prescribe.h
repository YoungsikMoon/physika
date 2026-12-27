// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "gpu/device.h"
#include "kernels/colliders/triangle_sweep.h"

namespace physika::particles {
using Points = std::vector<sweep::V>;
struct Key {
  float time,hold;
  Points targets,velocities;
};
struct Pose {
  uint32_t count,base,from,to;
  float data[12];
};
static_assert(sizeof(Pose)==64);
void prescribe(gpu::Device *,Pose,const Key &,const Key &,Points &,Points &);
}
