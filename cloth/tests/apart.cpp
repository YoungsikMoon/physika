// SPDX-License-Identifier: MIT OR Apache-2.0
// Does the no-crossing rule keep its word? Random pairs with random moves, many
// of them turning, sliding and nearly touching, against dense sampling in time.
#include "../src/near.h"
#include <random>
using namespace cloth;

int main() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1, 1);
  int yes = 0, wrong = 0, clear = 0, refused = 0, cut = 0, crossed = 0;
  for (int t = 0; t < 40000; t++) {
    Pair p{{0, 1, 2, 3}, bool(t & 1), 0, 1, 1, 0};
    std::vector<V3> x(4), d(4);
    for (auto &q : x)
      q = {u(rng), u(rng), u(rng) * .3};
    double size = std::pow(10., -3 + 3 * std::abs(u(rng)));
    for (auto &q : d)
      q = V3{u(rng), u(rng), u(rng)} * size;
    Near n = nearest(p, x.data());
    // Bring most of them close together.
    double gap = std::pow(10., -5 + 4 * std::abs(u(rng)));
    if (t % 4)
      for (int j = 0; j < (p.edges ? 2 : 1); j++)
        x[j] += n.n * (gap - n.d);
    n = nearest(p, x.data());
    if (!(n.d > 1e-9))
      continue;
    auto sample = [&](const std::vector<double> &w, int steps) {
      double m = 1e300;
      V3 y[4], last;
      for (int k = 0; k <= steps; k++) {
        for (int j = 0; j < 4; j++)
          y[j] = x[j] + d[j] * (w[j] * k / steps);
        Near q = nearest(p, y);
        // Passing through between two samples turns the direction round.
        m = std::min(m, k && dot(q.n, last) < 0 && q.d < 20 * size / steps ? 0. : q.d);
        last = q.n;
      }
      return m;
    };
    // Fast turns fool coarse samples, so what looks too close is looked at again.
    auto least = [&](const std::vector<double> &w, double enough) {
      double m = sample(w, 3000);
      return m < enough ? sample(w, 1000000) : m;
    };
    std::vector<double> w(4, 1.);
    double margin = .1 * n.d, m = sample(w, 3000);
    bool ok = apart(p, x, d, w, margin);
    if (ok)
      m = least(w, margin);
    yes += ok, wrong += ok && m < margin * (1 - 1e-6);
    clear += m > 1.5 * margin, refused += !ok && m > 1.5 * margin;
    // And after shortening nothing may come closer than it should.
    std::vector<char> fixed(4);
    shorten({p}, {n}, x, d, fixed, w);
    crossed += least(w, margin) < margin * (1 - 1e-6);
    cut++;
  }
  printf("%d moves called safe, %d of them wrongly\n", yes, wrong);
  printf("%d moves clearly safe, %d of them refused\n", clear, refused);
  printf("%d moves shortened, %d still too close\n", cut, crossed);
  bool bad = wrong || crossed || refused > clear / 50;
  puts(bad ? "FAIL" : "pass");
  return bad;
}
