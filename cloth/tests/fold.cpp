// SPDX-License-Identifier: MIT OR Apache-2.0
// A curtain of coarse cells comes down on the floor. What it can't show of its folds is hidden as shortening, which must
// not eat the cloth: at rest nearly all of its area is there to be seen. The finer the cells the more.
#include "../src/solver.cpp"
#include <cstdio>
#include <cstdlib>
using namespace cloth;

int main(int n, char **word) {
  Team team(Team::processors());
  Team::Use use(&team);
  int bad = 0;
  for (double cell : {.06, .03}) {
    if (n > 1 && atof(word[1]) != cell)
      continue;
    Scene s;
    int w = std::lround(.6 / cell), h = std::lround(.9 / cell);
    for (int i = 0; i <= w; i++)
      for (int j = 0; j <= h; j++)
        s.rest.push_back({i * cell - .3, .03 * sin(j * cell * 9 + i * cell * 4), .02 + j * cell});
    for (int i = 0; i < w; i++)
      for (int j = 0; j < h; j++) {
        int a = i * (h + 1) + j, b = a + h + 1;
        s.sheet.push_back({a, b, b + 1}), s.sheet.push_back({a, b + 1, a + 1});
      }
    s.cloth = s.rest.size();
    Fabric f; // soft cotton
    f.density = .081, f.warp = f.weft = 2196, f.shear = 32, f.bendWarp = f.bendWeft = 3.76e-6, f.friction = .45;
    s.fabrics = {f}, s.grain.assign(s.sheet.size(), {1, 0, 0});
    for (V3 p : {V3{-2, -2, 0}, V3{2, -2, 0}, V3{2, 2, 0}, V3{-2, 2, 0}})
      s.rest.push_back(p);
    s.body = {{s.cloth, s.cloth + 1, s.cloth + 2}, {s.cloth, s.cloth + 2, s.cloth + 3}};
    auto area = [&](const std::vector<V3> &x) {
      double a = 0;
      for (auto &t : s.sheet)
        a += norm(cross(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]])) / 2;
      return a;
    };
    Solver q(s);
    double all = area(s.rest), least = 1, top = 0;
    int left = 0;
    for (int k = 0; k < 36; k++) {
      for (int j = 0; j < 8; j++)
        left += !q.step(1 / 192., s.rest).solved;
      least = std::min(least, area(q.position()) / all);
    }
    for (int i = 0; i < s.cloth; i++)
      top = std::max(top, q.position()[i].z);
    double now = area(q.position()) / all;
    bool good = now > .85 && least > .6 && top < .3 && !left;
    printf("cells of %g mm: area %.3f at rest, %.3f at least, %.0f mm high, %d steps unsolved%s\n", cell * 1e3, now, least, top * 1e3, left, good ? "" : "  WRONG");
    bad += !good;
  }
  puts(bad ? "FAILED" : "good");
  return bad;
}
