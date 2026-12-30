// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
// A double as the sum of two floats, the second below the last digit of the first: 48 bits. Sums and products after Dekker and Knuth.
#ifdef __METAL_VERSION__
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#define LOCAL thread
#else
#include <cmath>
#define LOCAL
namespace metal = std;
#endif
#define D static inline
struct real {
  float h, l;
  real() LOCAL = default;
  real(float a) LOCAL : h(a), l(0) {}
  real(int a) LOCAL : h(float(a)), l(float(a - int(h))) {}
  real(float a, float b) LOCAL : h(a), l(b) {}
  explicit real(long a) LOCAL : h(float(a)), l(float(a - long(h))) {}
  explicit operator float() const LOCAL { return h + l; }
#ifdef __METAL_VERSION__
  explicit operator float() const device { return h + l; }
#else
  real(double a) : h(float(a)), l(float(a - h)) {}
  explicit operator double() const { return double(h) + l; }
#endif
  explicit operator long() const LOCAL { return long(h) + long(l); }
};
D real quick(float a, float b) { float s = a + b; return real(s, b - (s - a)); } // a is the larger
D real two(float a, float b) { float s = a + b, z = s - a; return real(s, (a - (s - z)) + (b - z)); }
D real operator+(real a, real b) {
  real s = two(a.h, b.h), t = two(a.l, b.l);
  s = quick(s.h, s.l + t.h);
  return quick(s.h, s.l + t.l);
}
D real operator-(real a) { return real(-a.h, -a.l); }
D real operator-(real a, real b) { return a + -b; }
D real operator*(real a, real b) {
  float p = a.h * b.h, e = metal::fma(a.h, b.h, -p);
  e = metal::fma(a.h, b.l, e), e = metal::fma(a.l, b.h, e);
  return quick(p, e);
}
D real operator/(real a, real b) {
  float q = a.h / b.h;
  real r = a - b * real(q);
  float p = r.h / b.h;
  r = r - b * real(p);
  return quick(q, p) + real(r.h / b.h);
}
#define BOTH(op) D real operator op(real a, float b) { return a op real(b); } D real operator op(float a, real b) { return real(a) op b; } D real operator op(real a, int b) { return a op real(b); }
BOTH(+) BOTH(-) BOTH(*) BOTH(/)
#undef BOTH
D bool operator<(real a, real b) { return a.h < b.h || (a.h == b.h && a.l < b.l); }
D bool operator>(real a, real b) { return b < a; }
D bool operator<=(real a, real b) { return a.h < b.h || (a.h == b.h && a.l <= b.l); }
D bool operator>=(real a, real b) { return b <= a; }
D bool operator==(real a, real b) { return a.h == b.h && a.l == b.l; }
#define SIDES(op) D bool operator op(real a, float b) { return a op real(b); } D bool operator op(float a, real b) { return real(a) op b; } D bool operator op(real a, int b) { return a op real(b); }
SIDES(<) SIDES(>) SIDES(<=) SIDES(>=) SIDES(==)
#undef SIDES
D real root(real a) {
  if (!(a.h > 0)) return real(0.f);
  float s = metal::sqrt(a.h);
  return quick(s, (a - real(s) * real(s)).h / (2 * s));
}
#undef LOCAL
#undef D
