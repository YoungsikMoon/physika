// SPDX-License-Identifier: MIT OR Apache-2.0
// What strand.h needs of a number: here one, or eight side by side.
#pragma once
#include <cmath>
#include <cstdint>

namespace hair {
enum { LANES = 8 };
typedef float F8 __attribute__((vector_size(32)));

template <class T> inline T pick(bool c, T a, T b) { return c ? a : b; }
inline float root(float a) { return std::sqrt(a); }
inline double root(double a) { return std::sqrt(a); }
inline float most(float a, float b) { return a > b ? a : b; }
inline double most(double a, double b) { return a > b ? a : b; }
inline float least(float a, float b) { return a < b ? a : b; }
inline double least(double a, double b) { return a < b ? a : b; }

typedef int32_t I8 __attribute__((vector_size(32)));
inline F8 pick(I8 c, F8 a, F8 b) { return c ? a : b; }
inline F8 most(F8 a, F8 b) { return a > b ? a : b; }
inline F8 least(F8 a, F8 b) { return a < b ? a : b; }
inline F8 root(F8 a) {
  F8 r;
#pragma omp simd
  for (int i = 0; i < LANES; i++) r[i] = __builtin_sqrtf(a[i]);
  return r;
}
} // namespace hair
