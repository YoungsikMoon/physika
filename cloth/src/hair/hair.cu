// SPDX-License-Identifier: MIT OR Apache-2.0
// The stages of a step on a card, a launch each. All that they do stands in strand.h and stages.h.
#ifndef __METAL_VERSION__
#define HAIR_FN __device__ __forceinline__
#define HERE
#define THERE
#define ADD(p, v) atomicAdd(p, v)
#define PAIRS
#define UNROLL _Pragma("unroll")
#define ADD2(p, a, b) atomicAdd((unsigned long long *)(p), (unsigned long long)((long long)(b) * 4294967296ll + (a)))
namespace hair {
HAIR_FN float pick(bool c, float a, float b) { return c ? a : b; }
HAIR_FN float root(float a) { return sqrtf(a); }
HAIR_FN float most(float a, float b) { return fmaxf(a, b); }
HAIR_FN float least(float a, float b) { return fminf(a, b); }
}
#include "stages.h"
#define STAGE(name) extern "C" __global__ void name(const World w)
#define ITEM int item = blockIdx.x * blockDim.x + threadIdx.x;
#define SOLVED solved
#endif
using namespace hair;
#define HAIR ITEM int hair = item; if (hair >= w.hairs) return;
#define CELLS ITEM int c = item; if (c >= w.nx * w.ny * w.nz) return;

STAGE(begin_) {
  HAIR
  begin(w, moves<float>(w, hair / w.lanes, hair % w.lanes, w.lanes));
  if (w.graded) lay(w, hair, true);
}
STAGE(lay_) { HAIR lay(w, hair); }
STAGE(settle_) { CELLS settle(w, c); }
STAGE(push_) { CELLS push(w, c); }
STAGE(meet_) { HAIR meet(w, hair); }
STAGE(touch_) { ITEM int i = item; if (i < w.touches) touch(w, i); }
STAGE(pose_) { ITEM int t = item; if (t < w.bodies) pose(w, t); }
#ifdef __METAL_VERSION__
STAGE(meets_) {
#else
extern "C" __global__ void meets_(const World w, bool solved) {
#endif
  ITEM int i = item;
  if (i < w.touches && meets(w, i, SOLVED)) atomicOr(w.mark + w.of[2 * i], BLOCKED);
}
STAGE(side_) { HAIR side(w, hair); }
STAGE(guard_) {
  HAIR
  int turns = guard(w, hair);
  if (turns > 0) atomicAdd(w.tally + 3, turns);
}
STAGE(solve_) {
  HAIR
  Moves<float> m = moves<float>(w, hair / w.lanes, hair % w.lanes, w.lanes);
  int k = 0;
  float far, part = 0;
  do {
    weigh(w, hair);
    far = sweep(m.s, w.h, m.loss, part);
    // Count each guide while it is still active. On Metal adding k after
    // the loop can count the first guide's rounds for its neighbours too.
    countRound(w.tally);
  } while (another(++k, far, w.enough));
  finish(w, m, far);
  if (!(far < w.enough)) atomicAdd(w.tally + 1, 1);
}
STAGE(look_) {
  HAIR
  if (w.mark[hair] & CAUGHT) atomicAdd(w.tally + 4, 1), atomicMax(w.tally + 5, hair + 1);
  int in = insidePoints(w, hair);
  if (in) atomicAdd(w.tally + 2, in);
}
#ifndef __METAL_VERSION__
// Numbers from one place to another.
extern "C" __global__ void keep_(float *to, const float *from, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) to[i] = from[i];
}
#endif
