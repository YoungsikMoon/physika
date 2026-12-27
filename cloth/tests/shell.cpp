// SPDX-License-Identifier: MIT OR Apache-2.0
// Two coarse bodies cross each other next to a cloth, at random. The surface that
// contact sees has to be the drawn one, and no edge of it may cross the crease.
#include "../src/solver.cpp"
#include <random>
using namespace cloth;

int main() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1, 1);
  double worst = 0;
  int across = 0, on = 0, most = 0;
  for (int run = 0; run < 30; run++) {
    Scene s;
    const int N = 20;
    for (int i = 0; i <= N; i++)
      for (int j = 0; j <= N; j++)
        s.rest.push_back({(i - N / 2) * .005, (j - N / 2) * .005, .2});
    s.cloth = s.rest.size();
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) {
        int a = i * (N + 1) + j, b = a + N + 1;
        s.sheet.push_back({a, b, b + 1}), s.sheet.push_back({a, b + 1, a + 1});
      }
    s.grain.assign(s.sheet.size(), {1, 0, 0});
    s.fabrics = {Fabric{}};
    for (int body = 0; body < 2; body++) { // octahedra with uneven corners
      int m = s.rest.size();
      for (V3 p : {V3{1, 0, 0}, V3{0, 1, 0}, V3{-1, 0, 0}, V3{0, -1, 0}, V3{0, 0, 1}, V3{0, 0, -1}})
        s.rest.push_back(p * .05 + V3{u(rng), u(rng), u(rng)} * .01 + V3{body ? .3 : -.3, 0, 0});
      for (int k = 0; k < 4; k++)
        s.body.push_back({m + k, m + (k + 1) % 4, m + 4}), s.body.push_back({m + (k + 1) % 4, m + k, m + 5});
    }
    Solver::Self e(s, {});
    for (int i = 0; i < e.c; i++)
      e.x[i].z = 0;
    for (int step = 0; step < 5; step++) { // the bodies meet in the middle and move
      std::vector<V3> to(s.rest.begin() + e.c, s.rest.end());
      for (int body = 0; body < 2; body++) {
        V3 by = V3{(body ? -.27 : .27) + .01 * u(rng), .02 * u(rng), .02 * u(rng)};
        for (int i = 0; i < 6; i++)
          to[6 * body + i] += by;
      }
      e.refine(to, 0), e.settle(to);
      for (size_t t = 0; t < e.shell.tri.size(); t++) {
        auto &f = e.shell.drawn[e.shell.from[t]];
        V3 z = unit(cross(to[f[1]] - to[f[0]], to[f[2]] - to[f[0]]));
        for (int k = 0; k < 3; k++) {
          int a = e.c + e.shell.tri[t][k], b = e.c + e.shell.tri[t][(k + 1) % 3];
          V3 p = e.goal[a];
          worst = std::max(worst, std::abs(dot(z, p - to[f[0]])));
          for (int j = 0; j < 3; j++)
            worst = std::max(worst, -dot(unit(cross(z, to[f[(j + 1) % 3]] - to[f[j]])), p - to[f[j]]));
          across += e.where[a] + e.where[b] == 1 && e.shell.fine[e.shell.from[t]];
          on += e.where[a] == 2;
        }
      }
      most = std::max<int>(most, e.shell.tri.size());
    }
  }
  bool good = worst < 1e-9 && !across && on;
  printf("shell: off the drawn surface %.2g m, edges across the crease %d, corners on it %d, triangles up to %d %s\n",
         worst, across, on, most, good ? "pass" : "FAIL");
  return !good;
}
