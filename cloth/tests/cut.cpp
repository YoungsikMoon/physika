// SPDX-License-Identifier: MIT OR Apache-2.0
// Is a flat sheet free of cuts whichever way it is turned, and does the exact
// sign agree with whole numbers?
#include "../src/tangle.h"
#include <cstdio>
#include <random>
using namespace cloth;

int main() {
  std::mt19937 rng(4);
  std::uniform_real_distribution<double> u(-1, 1);
  int bad = 0, n = 12;
  for (int turn = 0; turn < 40; turn++) {
    V3 a = unit({u(rng), u(rng), u(rng)}), b = unit(cross(a, {u(rng), u(rng), u(rng)})), o{u(rng), u(rng), u(rng)};
    if (turn == 0)
      a = {1, 0, 0}, b = {0, 1, 0};
    std::vector<V3> x;
    std::vector<Tri> t;
    for (int i = 0; i <= n; i++)
      for (int j = 0; j <= n; j++) {
        x.push_back(o + a * (i * .04) + b * (j * .04));
        if (i < n && j < n) {
          int k = i * (n + 1) + j, l = k + n + 1;
          t.push_back({k, l, l + 1}), t.push_back({k, l + 1, k + 1});
        }
      }
    std::shuffle(t.begin(), t.end(), rng);
    int cuts = 0;
    Cut c[2];
    for (size_t i = 0; i < t.size(); i++)
      for (size_t j = i + 1; j < t.size(); j++)
        cuts += cut(x.data(), t[i], t[j], c);
    bad += cuts > 0;
    if (cuts)
      printf("a flat sheet cuts itself %d times\n", cuts);
  }
  std::uniform_int_distribution<int> w(-3, 3);
  for (int k = 0; k < 200000; k++) {
    V3 r[4];
    long long q[4][3];
    double big = k % 2 ? 1 : .0009765625; // a power of two, so exact
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 3; j++)
        q[i][j] = w(rng) + (k % 3 ? 0 : 1000000), r[i][j] = q[i][j] * big;
    long long d[3][3];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        d[i][j] = q[i + 1][j] - q[0][j];
    long long g = d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1]) - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0]) +
                  d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
    const double one[4] = {1, 1, 1, 1};
    bad += volume(r, one) != (g > 0) - (g < 0);
  }
  puts(bad ? "FAIL" : "pass");
  return bad;
}
