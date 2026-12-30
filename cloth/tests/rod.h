// SPDX-License-Identifier: MIT OR Apache-2.0
// One hair against known answers.
#include "../src/hair/lanes.h"
#include <cstdio>
#include <functional>
#ifdef TEST_METAL
#include "../src/card/apple.h"
#include <type_traits>

#include "../src/card/real.h"
namespace hair {
inline real most(real a, real b) { return a > b ? a : b; }
inline real least(real a, real b) { return a < b ? a : b; }
}
static card::Card gpu;
#endif
#include "../src/hair/groom.h"
using namespace hair;
#include "rod-step.h"

struct Fibre { double r = 40e-6, E = 4e9, rho = 1300, nu = .4, loss = 0; };

template <class T> struct One {
  int n;
  Fibre f;
  std::vector<T> store;
  std::vector<D3> v;
  std::vector<Sample<double>> last, now;
  Strand<T> s;
  int rounds = 0, worst = 0;
  static constexpr int width[13] = {1, 1, 2, 3, 3, 4, 3, 3, 3, 6, 3, WORK, 0};
  One(const std::vector<D3> &x, Fibre f, double hold, D3 g, bool straight = false) : n((int)x.size()), f(f), store(n * 80), v(n, D3{0, 0, 0}), last(n), now(n) {
    T *p = store.data();
    Rows<T> *rows[] = {&s.length, &s.mass, &s.bend, &s.rest, &s.x, &s.q, &s.pull, &s.target, &s.force, &s.firm, &s.was, &s.work};
    for (int i = 0; i < 12; i++) *rows[i] = {p, 1}, p += n * width[i];
    s.rows = n, s.count = (T)n;
    double A = M_PI * f.r * f.r, EI = f.E * A * f.r * f.r / 4, GJ = EI / (1 + f.nu);
    std::vector<double> l(n), m(n), ei(n, EI), gj(n, GJ);
    for (int i = 1; i < n; i++) l[i] = std::sqrt(dot(x[i] - x[i - 1], x[i] - x[i - 1]));
    for (int i = 0; i < n; i++) m[i] = f.rho * A * .5 * (l[i] + (i + 1 < n ? l[i + 1] : 0));
    std::vector<Q4<double>> q(n);
    frames(x.data(), n, q.data());
    std::vector<D3> w(n), k(n);
    for (int i = 0; i < n; i++) w[i] = g * m[i];
    rest(x.data(), q.data(), l.data(), ei.data(), gj.data(), w.data(), n, hold, 1e9, k.data());
    for (int i = 0; i < n; i++) {
      s.length.one(i, l[i]), s.mass.one(i, m[i]), s.bend.at(i, 2, 0) = EI, s.bend.at(i, 2, 1) = GJ;
      auto c = straight ? D3{0, 0, 0} : k[i];
      s.rest.v3(i, V3<T>{(T)c.x, (T)c.y, (T)c.z}), s.x.v3(i, V3<T>{(T)x[i].x, (T)x[i].y, (T)x[i].z});
      s.q.q4(i, Q4<T>{(T)q[i].x, (T)q[i].y, (T)q[i].z, (T)q[i].w});
    }
  }
#ifdef TEST_METAL
  // Pass the same rows to Metal, including the test's high precision reference as pairs.
  using Number = std::conditional_t<std::is_same_v<T, float>, float, real>;
  card::Ptr data = 0, count = 0, samples = 0;
  ~One() { if (data) gpu.free(data), gpu.free(count), gpu.free(samples); }
  Rod<Number> upload(double h, double tolerance, card::Ptr trace = 0) {
    if (!data) {
      data = gpu.room(store.size() * sizeof(Number));
      count = gpu.room(gpu.piece * sizeof(int));
      samples = gpu.room((1 + gpu.piece) * n * sizeof(Sample<real>));
    }
    auto *p = static_cast<Number *>(gpu.at(data));
    std::copy(store.begin(), store.end(), p);
    auto rows = [&](Rows<T> r) { return Rows<Number>{(Number *)(data + (r.p - store.data()) * sizeof(Number)), 1}; };
    Strand<Number> rod{s.rootCondition, n, Number(n), rows(s.length), rows(s.mass), rows(s.bend), rows(s.rest), rows(s.x), rows(s.q),
                       rows(s.pull), rows(s.target), rows(s.force), rows(s.firm), rows(s.was), rows(s.work)};
    return {rod, Number(h), Number(f.loss), Number(tolerance), (int *)count, (Number *)trace};
  }
  void download() {
    auto *p = static_cast<Number *>(gpu.at(data));
    if constexpr (std::is_same_v<T, Number>) std::copy_n(p, store.size(), store.begin());
    else for (size_t i = 0; i < store.size(); i++) store[i] = double(p[i]);
  }
  int solve(double h, double tolerance, card::Ptr trace) {
    auto args = upload(h, tolerance, trace);
    gpu.dispatch(sizeof(T) == 4 ? "traceSingle" : "traceWide", 1, &args, sizeof args);
    gpu.wait();
    download();
    return *(int *)gpu.at(count);
  }
#endif
  D3 at(int i) { auto a = s.x.v3(i); return {double(a.x), double(a.y), double(a.z)}; }
  void prepare(double h, D3 g) {
    for (int i = 0; i < n; i++) last[i].v = v[i];
    predict(s, h, g, last.data(), now.data());
  }
  void finish(double h, int k) {
    rounds += k, worst = std::max(worst, k);
    observe(s, 1 / h, now.data());
    for (int i = 0; i < n; i++) v[i] = now[i].v;
  }
  void run(int steps, double h, D3 g, double tolerance, std::function<void()> check = {}, const float *roots = nullptr) {
#ifdef TEST_METAL
    // Each dispatch takes the preceding sample as its initial velocity. Only
    // wait at the end of a cloth-sized buffer, then inspect every sample.
    auto rod = upload(h, tolerance);
    struct Step {
      Rod<Number> rod;
      real h, per;
      V3<real> gravity;
      card::Ptr now;
      int shake;
      float root;
    };
    auto *rows = static_cast<Sample<real> *>(gpu.at(samples));
    auto *counts = static_cast<int *>(gpu.at(count));
    for (int i = 0; i < n; i++) rows[i].v = {v[i].x, v[i].y, v[i].z};
    for (int base = 0; base < steps; base += gpu.piece) {
      int batch = std::min(gpu.piece, steps - base);
      for (int j = 0; j < batch; j++) {
        rod.rounds = (int *)(count + j * sizeof(int));
        Step args{rod, h, 1 / h, {g.x, g.y, g.z}, samples + (j + 1) * n * sizeof(*rows), roots != nullptr, roots ? roots[base + j] : 0};
        gpu.dispatch(sizeof(T) == 4 ? "singleRod" : "wideRod", 1, &args, sizeof args);
      }
      gpu.wait();
      for (int j = 0; j < batch; j++) {
        rounds += counts[j], worst = std::max(worst, counts[j]);
        if (check) {
          for (int i = 0; i < n; i++) {
            auto &p = rows[(j + 1) * n + i];
            s.x.v3(i, {T(double(p.x.x)), T(double(p.x.y)), T(double(p.x.z))});
            v[i] = {double(p.v.x), double(p.v.y), double(p.v.z)};
          }
          check();
        }
      }
      std::copy_n(rows + batch * n, n, rows);
    }
    for (int i = 0; i < n; i++) v[i] = {double(rows[i].v.x), double(rows[i].v.y), double(rows[i].v.z)};
    download();
#else
    for (int i = 0; i < steps; i++) {
      if (roots) s.x.at(0, 3, 0) = roots[i];
      prepare(h, g);
      int k = 0;
      T part = {};
      while (k++ < 50 && sweep<T>(s, (T)h, (T)f.loss, part) > tolerance) ;
      finish(h, k);
      if (check) check();
    }
#endif
  }
};

static std::vector<D3> line(int n, double l, D3 d) {
  std::vector<D3> x(n);
  for (int i = 0; i < n; i++) x[i] = d * (l * i / (n - 1));
  return x;
}
