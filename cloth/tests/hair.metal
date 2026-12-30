// SPDX-License-Identifier: MIT OR Apache-2.0
// The rod test calls sweep directly with its own forces, time steps and stopping rule.
#include "../src/card/metal.h"
namespace hair {
inline real pick(bool c, real a, real b) { return c ? a : b; }
inline real most(real a, real b) { return a > b ? a : b; }
inline real least(real a, real b) { return a < b ? a : b; }
}
#include "../src/hair/hair.metal"

#include "grip-step.h"
#include "rod-step.h"

template <bool record, class T> inline void test(Rod<T> a) {
  int k = 0;
  T part = {};
  while (k++ < 50) {
    T residual = sweep(a.s, a.h, a.loss, part);
    if (record) {
      *a.trace++ = residual;
      *a.trace++ = part;
      for (int j = 0; j < a.s.rows; j++) {
        for (int c = 0; c < 3; c++) *a.trace++ = a.s.x.at(j, 3, c);
        for (int c = 0; c < 4; c++) *a.trace++ = a.s.q.at(j, 4, c);
      }
    }
    if (!(residual > a.tolerance)) break;
  }
  *a.rounds = k;
}
template <class T> struct Step {
  Rod<T> rod;
  real h, per;
  V3<real> gravity;
  device Sample<real> *now;
  int shake;
  float root;
};

template <class T> inline void advance(Step<T> a) {
  if (a.shake) a.rod.s.x.at(0, 3, 0) = T(a.root);
  predict(a.rod.s, a.h, a.gravity, a.now - a.rod.s.rows, a.now);
  test<false>(a.rod);
  observe(a.rod.s, a.per, a.now);
}
kernel void singleRod(const device Step<float> &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (!i) advance(a);
}
kernel void wideRod(const device Step<real> &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (!i) advance(a);
}
kernel void traceSingle(const device Rod<float> &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (!i) test<true>(a);
}
kernel void traceWide(const device Rod<real> &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (!i) test<true>(a);
}
