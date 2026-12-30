// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
// Test integration, in double precision even for a float solve. Keep every sample.
template <class W> struct Sample { V3<W> x, v; };

template <class T, class W> HAIR_FN void predict(HERE const Strand<T> &s, W h, V3<W> gravity,
                                                const THERE Sample<W> *last, THERE Sample<W> *now) {
  for (int i = 0; i < s.rows; i++) {
    V3<T> p = s.x.v3(i);
    V3<W> x = {W(p.x), W(p.y), W(p.z)};
    now[i].x = x;
    if (i + 1 < s.rows) s.was.v3(i, curl(s.q.q4(i), s.q.q4(i + 1)));
    V3<W> y = x + last[i].v * h + gravity * (h * h);
    s.target.v3(i, V3<T>{T(y.x), T(y.y), T(y.z)});
  }
}

template <class T, class W> HAIR_FN void observe(HERE const Strand<T> &s, W per, THERE Sample<W> *now) {
  for (int i = 0; i < s.rows; i++) {
    V3<T> p = s.x.v3(i);
    V3<W> x = {W(p.x), W(p.y), W(p.z)};
    now[i].v = (x - now[i].x) * per;
    now[i].x = x;
  }
}

template <class T> struct Rod {
  Strand<T> s;
  T h, loss, tolerance;
  THERE int *rounds;
  THERE T *trace;
};
