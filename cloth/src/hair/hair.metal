// SPDX-License-Identifier: MIT OR Apache-2.0
// The same launches as CUDA. World changes at every step, so pass a copy with the dispatch.
#include "../card/metal.h"
#undef F
#define HAIR_FN inline
#define UNROLL _Pragma("unroll")
#define ATOMIC(op, p, v) metal::atomic_fetch_##op##_explicit((device metal::atomic_int *)(p), int(v), metal::memory_order_relaxed)
#define atomicAdd(p, v) ATOMIC(add, p, v)
#define atomicMax(p, v) ATOMIC(max, p, v)
#define atomicOr(p, v) ATOMIC(or, p, v)
#define ADD(p, v) atomicAdd(p, v)
#define ADD2(p, a, b) (ADD(p, a), ADD((p) + 1, b))

namespace hair {
inline float pick(bool c, float a, float b) { return c ? a : b; }
inline float root(float a) { return metal::sqrt(a); }
inline float most(float a, float b) { return metal::fmax(a, b); }
inline float least(float a, float b) { return metal::fmin(a, b); }
}
#include "stages.h"
#define STAGE(name) kernel void name(const device Dispatch &args [[buffer(1)]], uint index [[thread_position_in_grid]])
#define ITEM const device World &w = args.world; int item = args.first + index;
#define SOLVED args.solved
#include "hair.cu"
