// SPDX-License-Identifier: MIT OR Apache-2.0
// What kernels.cu needs to be read by Metal's compiler: CUDA's words, and two floats where it has a double.
#pragma once
#include <metal_stdlib>
#define half half_ // a type here
#define float2 pair2 // its two numbers can be passed by reference
struct pair2 { float x, y; };
#define double3 real3
typedef unsigned long u64;
typedef long i64;
typedef metal::float3 float3;
typedef metal::float4 float4;
typedef metal::int2 int2;
typedef metal::int3 int3;
typedef metal::int4 int4;

#include "real.h"
#define D static inline
D float expm1_(float x) { // near 0 its series, to the last digit but one
  float s = x * (1 + x * (1 / 2.f + x * (1 / 6.f + x * (1 / 24.f + x * (1 / 120.f + x * (1 / 720.f + x / 5040.f))))));
  return metal::fabs(x) < .5f ? s : metal::fast::exp(x) - 1;
}
// From here on as the compiler likes it, as long as no number and too large stay what they are: a third less time.
#pragma METAL fp contract(fast)
#pragma METAL fp math_mode(relaxed)
struct double3 { real x, y, z; };
D double3 operator+(double3 a, double3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D double3 operator-(double3 a, double3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D double3 operator*(double3 a, real s) { return {a.x * s, a.y * s, a.z * s}; }
#undef D
#define double real

#define make_int2 int2
#define make_int4 int4
#define make_float2(...) (pair2{__VA_ARGS__})
#define make_float3 float3
#define make_float4 float4
#define make_double3(...) (double3{__VA_ARGS__})
#define __float_as_int as_type<int>
#define __float_as_uint as_type<unsigned>
#define __int_as_float as_type<float>
#define __uint_as_float as_type<float>
#define printf(...)
#define F
#define OPERATOR friend
#define HERE thread
#define THERE device

// How things lie in memory, as the host lays them: numbers in threes without a gap.
template <class T> struct Lies { typedef T type; };
template <> struct Lies<float3> { typedef metal::packed_float3 type; };
template <> struct Lies<int3> { typedef metal::packed_int3 type; };
#define WIDE(k) alignas(k)
#define WITHIN static inline
#define PTR(t, name) device Lies<t>::type *name;

// An argument of a kernel: a float, an int, or a number that the host doesn't know yet, a counter as it was when it was read, and so much more.
struct Word { uint bits, kind; int more; };
struct Number {
  float real_;
  int whole;
  operator float() const thread { return real_; }
  operator int() const thread { return whole; }
};
template <class G> static inline Number given(constant G &g, constant Word &w) {
  if (w.kind == 0) return {as_type<float>(w.bits), int(as_type<float>(w.bits))};
  int k = w.kind == 1 ? int(w.bits) : g.seen[w.bits >> 4].count[w.bits & 15] + w.more;
  return {float(k), k};
}
