// SPDX-License-Identifier: MIT OR Apache-2.0
// Is the force the derivative of the energy, and the matrix that of the force?
// Two crumpled layers with a curved rest shape, over a body, everything acting.
#include "../src/solver.cpp"
#include <random>
using namespace cloth;

int main() {
  Team team(Team::processors());
  Team::Use use(&team);
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-1, 1);
  int N = 8, bad = 0;
  int at[2][9][9]; // the layers are joined round the rim, a cushion
  Scene s;
  for (int l = 0; l < 2; l++)
    for (int i = 0; i <= N; i++)
      for (int j = 0; j <= N; j++) {
        double a = i * .01 + .002 * u(rng) * (i % N > 0), b = j * .01 + .002 * u(rng) * (j % N > 0);
        bool rim = i % N == 0 || j % N == 0;
        at[l][i][j] = l && rim ? at[0][i][j] : s.rest.size();
        if (!(l && rim))
          s.rest.push_back({a, b, .0009 * l + .3 * a * a});
      }
  s.cloth = s.rest.size();
  for (int l = 0; l < 2; l++)
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) {
        int a = at[l][i][j], b = at[l][i + 1][j], d = at[l][i + 1][j + 1], e = at[l][i][j + 1];
        std::array<Tri, 2> two{{{a, b, d}, {a, d, e}}};
        if (i < N / 2 != j < N / 2) // no triangle with all corners on the rim
          two = {{{a, b, e}, {b, d, e}}};
        for (auto t : two)
          s.sheet.push_back(l ? t : Tri{t[0], t[2], t[1]}), s.fabric.push_back(l);
      }
  s.grain.assign(s.sheet.size(), unit(V3{1, .4, 0}));
  Fabric f;
  f.damping = 1e-3, f.linearity = .7, f.load = 20; // bent within the strains here
  Fabric other = f;
  other.friction = .7, other.grip = 1.5, other.drag = 3, other.thickness *= 1.2, other.warp *= 2;
  s.fabrics = {f, other}, s.air = 1.2, s.wind = {3, 2, 1}, s.loads = {{{20, 30, 10}, 200, 700}, {{-10, 0, 40}, 100, 0}};
  int m = s.rest.size();
  for (V3 p : {V3{-.05, -.05, -.0125}, V3{.15, -.05, -.0125}, V3{.05, .2, -.0125}, V3{.05, .05, -.0008}})
    s.rest.push_back(p);
  s.body = {{m, m + 1, m + 3}, {m + 1, m + 2, m + 3}, {m + 2, m, m + 3}};
  for (double lt : {.95, .712, .5}) { // does the thread curve give back what was measured?
    Solver::Self::Thread k(8900, lt, 490);
    double w = 0, e = 490 / 8900.;
    for (int i = 0; i < 1000; i++)
      w += k((i + .5) / 1000 * e).force * e / 1000;
    printf("linearity %.3f: %.4f, force at the end %.2f, energy %.6f\n", lt, w / (245 * e), k(e).force, k(e).energy / w);
    bad += std::abs(w / (245 * e) - lt) > 1e-4 || std::abs(k(e).force - 490) > 1e-6 || std::abs(k(e).energy / w - 1) > 1e-4;
  }
  s.seams = {{0, 40}, {7, 90}, {30, 31}}, s.sewing = 1e9;
  s.struts = {{3, 50, .02, 300, 100}, {12, 100, .2, 300, 100}}, s.loads[0].filling = 900;
  for (int i = 0; i < s.cloth; i++)
    s.tie.push_back(i % 5 ? 0 : 50);
  for (size_t i = 0; i < s.sheet.size(); i++)
    s.blown.push_back(i % 3 / 2.), s.shrink.push_back(1 - .001 * (i % 4));
  Solver::Self q(s, {});
  auto &e = q;
  // A state in the middle of a step: moved, pressed and rubbing.
  e.sew(.02);
  e.h = .005, e.friction = .4, e.inert.assign(e.n, 1 / (e.h * e.h)), e.safe = 0;
  e.before.assign(3 * e.el.size(), .001);
  e.y = e.x0 = e.origin = e.goal = e.x;
  for (int i = 0; i < e.c; i++)
    e.x[i] += V3{u(rng), u(rng), .1 * u(rng)} * 1e-4;
  for (int i = e.c / 2; i < e.c; i++)
    e.x[i].z -= 3e-4;
  for (int i = 0; i < e.c; i++)
    e.y[i] = e.x[i] + V3{u(rng), u(rng), u(rng)} * 1e-3;
  e.v.assign(e.n, {.1, .2, .3}), e.blow();
  e.search(e.x, e.x), e.measure(e.x), e.grip();
  e.assemble();
  int touching = 0;
  for (size_t i = 0; i < e.pair.size(); i++)
    touching += e.near[i].d < e.pair[i].reach;
  printf("%d points, %d pairs touching, %zu rubbing, %zu curved triangles\n", e.c, touching,
         e.rub.size(), e.bend.curved.size());
  bad += !touching || e.rub.empty() || e.bend.curved.empty();
  auto x = e.x, g = e.grad;
  double worst = 0;
  for (int t = 0; t < 20; t++) {
    std::vector<V3> d(e.n);
    for (int i = 0; i < e.c; i++)
      if (t < 10 || i == t * 6)
        d[i] = {u(rng), u(rng), u(rng)};
    double slope = 0, best = 1e9;
    for (int i = 0; i < e.c; i++)
      slope += dot(g[i], d[i]);
    for (double r : {1e-7, 1e-8, 1e-9}) {
      double w[2];
      for (int k = 0; k < 2; k++) {
        for (int i = 0; i < e.c; i++)
          e.x[i] = x[i] + d[i] * (k ? -r : r);
        w[k] = e.energy(e.x);
      }
      best = std::min(best, std::abs((w[0] - w[1]) / (2 * r) / slope - 1));
    }
    worst = std::max(worst, best);
  }
  printf("force against energy: relative error %.2g\n", worst);
  bad += worst > 1e-5;
  // The matrix leaves out only how nearly parallel edges fade. That costs
  // rounds, not accuracy.
  double blocks = 0;
  e.x = x, e.measure(x), e.assemble();
  worst = 0;
  for (int t = 0; t < 10; t++) {
    std::vector<V3> d(e.n), hd(e.n), a[2];
    for (int i = 0; i < e.c; i++)
      d[i] = {u(rng), u(rng), u(rng)};
    e.x = x, e.measure(x), e.assemble();
    e.multiply(d, hd);
    // The matrix that the preconditioner reads, block by block, is the same.
    std::vector<V3> rows(e.n);
    for (int i = 0; i < e.c; i++)
      e.entries(i, [&](int j, const M3 &b) { rows[i] += b * d[j]; });
    for (int i = 0; e.pumped() && i < e.c; i++) // the air in a bag is left out
      for (int j = 0; j < e.c; j++)
        if (e.bagAt[i] == e.bagAt[j])
          rows[i] += e.swell[i] * (dot(e.swell[j], d[j]) * e.bag[e.bagAt[i]].firm);
    double off = 0, all = 0;
    for (int i = 0; i < e.c; i++)
      if (!e.held[i])
        off += dot(rows[i] - hd[i], rows[i] - hd[i]), all += dot(hd[i], hd[i]);
    blocks = std::max(blocks, sqrt(off / all));
    double r = 1e-8;
    for (int k = 0; k < 2; k++) {
      for (int i = 0; i < e.c; i++)
        e.x[i] = x[i] + d[i] * (k ? -r : r);
      e.measure(e.x);
      e.assemble();
      a[k] = e.grad;
    }
    double num = 0, den = 0;
    for (int i = 0; i < e.c; i++) {
      V3 z = (a[0][i] - a[1][i]) * (1 / (2 * r)) - hd[i];
      num += dot(z, z), den += dot(hd[i], hd[i]);
    }
    worst = std::max(worst, sqrt(num / den));
  }
  printf("matrix against force: relative error %.2g\n", worst);
  bad += worst > 1e-2;
  printf("matrix in blocks against its product: relative error %.2g\n", blocks);
  bad += blocks > 1e-9;
  puts(bad ? "FAIL" : "pass");
  return bad;
}
