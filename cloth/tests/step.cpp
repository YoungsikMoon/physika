// SPDX-License-Identifier: MIT OR Apache-2.0
// Is the force the derivative of the energy, and the matrix that of the force?
// Two crumpled layers with a curved rest shape, over a body, everything acting.
#include "../src/solver.cpp"
#include <random>
#include <sstream>
using namespace cloth;

// Close two triangular panels around air, press them exactly flat, then
// release them. A closed-only load distinguishes a seal from tied stitches.
static bool pressed() {
  constexpr double dt = 1. / 1024, gap = dt / 2;
  Scene s;
  s.cloth = 6, s.gravity = {}, s.fabrics = {Fabric{}};
  s.rest = {{0, 0, gap}, {.125, 0, gap}, {0, .125, gap}, {}, {.125, 0, 0}, {0, .125, 0}};
  for (auto &p : s.rest)
    p.z += 1;
  s.sheet = {{0, 1, 2}, {3, 5, 4}}, s.grain.assign(2, {1, 0, 0});
  s.seams = {{0, 3}, {1, 4}, {2, 5}}, s.ghost = {1, 1};
  Options o;
  o.order = 1;
  Solver q(s, o), resumed(s, o), rebuilt(s, o), gas(s, o);
  // Start held so the solver adds no wrinkle to the planar faces.
  s.pinned.assign(6, 1);
  std::stringstream start;
  Solver(s, o).save(start);
  q.load(start);
  auto move = [&](double speed) {
    for (int i = 0; i < 3; i++)
      q.velocity()[i].z = speed;
    q.step(dt, s.rest);
  };
  // The first step ties the stitches. Pressing before the next step
  // leaves no air to close around. Keep this for a rejected trial.
  move(-gap / dt);
  q.velocity().assign(6, {});
  std::stringstream open;
  q.save(open);
  move(gap / dt);
  move(0);
  move(-gap / dt);
  q.velocity().assign(6, {});
  for (auto p : q.position())
    if (p.z != 1)
      return printf("press left %.12g m\n", p.z - 1), false;
  // Open the flat bag by half a tick of volume. The line search must
  // see the work of the same capped pressure as the first linear solve.
  Solver::Self air(s, o);
  air.bundle(air.sewn.front(), true);
  air.s.loads[0].gas = 101325;
  air.x = q.position();
  air.fill();
  const auto &bag = air.bag[air.sewn.front().bag];
  double flatEnergy = air.air(air.x);
  for (int i = 0; i < 3; i++)
    air.x[i].z += 0x1p-46; // area 1/128
  double work = flatEnergy - air.air(air.x);
  if (!(std::abs(work / (bag.press * 0x1p-53) - 1) < 1e-10))
    return printf("flat gas did %.9g J of work at %.9g Pa\n", work, bag.press), false;
  std::stringstream saved;
  q.save(saved), resumed.load(saved);
  std::istringstream flat(saved.str());
  gas.load(flat);
  gas.loads()[0].gas = 101325;
  gas.step(dt, s.rest);
  for (auto p : gas.position())
    if (!std::isfinite(norm(p)))
      return printf("gas after resuming flat is not finite\n"), false;
  if (!(gas.position()[0].z > gas.position()[3].z))
    return printf("the sealed gas did not separate the panels\n"), false;
  rebuilt.follow(q, {0, 1, 2, 3, 4, 5}, {0, 1, 2}, std::vector<V3>(6));
  for (auto p : {&q, &resumed, &rebuilt}) {
    p->loads()[0].more = 10;
    p->step(dt, s.rest);
  }
  double lift = q.position()[0].z - 1;
  q.load(open);
  q.step(dt, s.rest);
  printf("lift %.9g m, resumed %.9g, rebuilt %.9g, rejected %.9g\n", lift, resumed.position()[0].z - 1,
         rebuilt.position()[0].z - 1, q.position()[0].z - 1);
  return lift > 0 && lift == resumed.position()[0].z - 1 && lift == rebuilt.position()[0].z - 1 && q.position()[0].z == 1;
}

// A break that removes only a strut must not release the rest of the sheet.
static bool stillHeld() {
  Scene s;
  s.cloth = 3;
  s.rest = {{0, 0, .001}, {.02, 0, .001}, {0, .02, .001}, {-1, -1, 0}, {1, -1, 0}, {0, 1, 0}};
  s.sheet = {{0, 1, 2}}, s.fabric = {0}, s.fabrics = {Fabric{}}, s.grain = {{1, 0, 0}};
  s.body = {{3, 4, 5}}, s.gravity = {2, 0, -9.81};
  Scene linked = s;
  linked.struts = {{0, 1, .02, 100, 100}};
  Solver a(linked), b(s);
  double dt = 1. / 384;
  for (int k = 0; k < 32; k++)
    if (!a.step(dt, s.rest).arrived)
      return false;
  std::ostringstream after, released;
  b.follow(a, {0, 1, 2}, {}, std::vector<V3>(3));
  b.finish(dt); // the intact step counts towards the time held
  b.save(after);
  b.finish(dt); // a whole frame without contact releases the springs
  b.save(released);
  return after.str().size() > released.str().size();
}

int main() {
  Team team(Team::processors());
  Team::Use use(&team);
  if (!pressed())
    return 1;
  // One panel is still caught after cleanup. The other is pinned.
  for (int link = 0; link < 6; link++) {
    Scene panels;
    panels.rest = {{}, {.1, 0, 0}, {0, .1, 0}, {.11, 0, 0}, {.21, 0, 0}, {.11, .1, 0}};
    panels.sheet = {{0, 1, 2}, {3, 4, 5}}, panels.cloth = 6;
    panels.fabrics = {Fabric{}}, panels.grain.assign(2, {1, 0, 0});
    panels.pinned = {1, 0, 0, 0, 0, 0};
    if (link == 1)
      panels.seams = {{1, 3}}, panels.sewing = 100;
    if (link == 2)
      panels.struts = {{1, 3, .01, 100, 100}};
    if (link == 3)
      panels.seams = {{1, 3}}, panels.thread = {0};
    if (link >= 4)
      panels.struts = {{1, 3, .01, 0, 0}};
    if (link == 5)
      panels.net = 2, panels.mass.assign(6, .01);
    Solver::Self q(panels, {});
    q.astray[4] = 1;
    bool refused = false;
    try {
      q.checkSupport();
    } catch (const std::runtime_error &) {
      refused = true;
    }
    if (refused != (link == 0 || link >= 3))
      return printf("wrong support decision with link %d\n", link), 1;
  }
  // At one percent compression a thread with no bending strength buckles freely.
  Solver::Self::Patch flat;
  flat.k[0] = 1000;
  flat.buckle[0] = 1e-4;
  auto soft = flat.squash(-.01, 0);
  flat.buckle[0] = 0;
  auto free = flat.squash(-.01, 0);
  if (std::abs(free.force) > std::abs(soft.force) || free.slope != 0 || free.energy != 0)
    return printf("compression jumps from %g to %g at zero bend\n", soft.force, free.force), 1;
  // A jump in rest shape may retain the speed of a support, not that of a distant moving body.
  {
    Scene s;
    s.rest = {{}, {.1, 0, 0}, {0, .1, 0}, {5, 0, 0}, {6, 0, 0}, {5, 1, 0}};
    s.cloth = 3, s.sheet = {{0, 1, 2}}, s.body = {{3, 4, 5}};
    s.fabrics = {Fabric{}}, s.grain = {{1, 0, 0}}, s.gravity = {};
    s.settle = {1, 0, 0};
    Solver::Self q(s, {});
    q.h = .01, q.x0 = q.was = q.goal = s.rest;
    for (int i = 3; i < 6; i++)
      q.goal[i].x += q.h;
    for (double speed : {0., 1.}) {
      q.v.assign(6, {1.5, 0, 0});
      for (int i = 3; i < 6; i++)
        q.v[i].x = 1;
      q.calmed(std::vector<V3>(6, {speed, 0, 0}));
      if (std::abs(q.v[0].x - speed) > 1e-6)
        return printf("distant body changed speed from %g to %g\n", speed, q.v[0].x), 1;
    }
    if (Solver::Self::urged({1, 0, 0}, {}, {1.5, 0, 0}, 1).x != 1)
      return 1;
  }
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-1, 1);
  int N = 8, bad = 0;
  if (!stillHeld())
    puts("lost the sticking contacts on removing a strut"), bad++;
  {
    // One call, one Newton round. A falling triangle needs a correction
    // of g*dt, too large over the whole interval but small enough over
    // either half. A separate pinned strut is unloaded at both ends of
    // the interval and fully compressed only at the shared midpoint.
    Scene fall;
    fall.cloth = 5;
    fall.rest = {{0, 0, 0}, {.1, 0, 0}, {0, .1, 0}, {1, 0, 0}, {1, 0, -1}};
    fall.sheet = {{0, 1, 2}}, fall.grain = {{1, 0, 0}}, fall.fabrics = {Fabric{}};
    fall.pinned = {0, 0, 0, 1, 1}, fall.struts = {{3, 4, 1, 100, 100}};
    auto to = fall.rest;
    to[4].z = 1;
    Options o;
    o.rounds = 1, o.halvings = 1;
    double dt = 1.5 * o.speed / -fall.gravity.z;
    auto free = Solver(fall, o).step(dt, to);
    fall.limits = {{0, .5, 1.5}};
    auto trial = Solver(fall, o).step(dt, to);
    if (!free.solved || free.parts != 2 || !trial.arrived || !trial.solved || trial.until != 0 ||
        trial.over.size() != 1 || trial.over.front().first != 0 || trial.over.front().second != -1) {
      printf("missed the break in the first half: %d steps, %zu breaks at %.6g\n", free.parts, trial.over.size(), trial.until);
      bad++;
    }
  }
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
  { // A changing self gap still needs room on reload when it is less than the physical thickness.
    Scene layers = s;
    layers.selfContact.assign(2, {1., f.thickness / 10});
    auto was = Solver::Self(layers, {}).kept();
    layers.selfContact.assign(2, {1., f.thickness / 5});
    if (!Solver::Self(layers, {}).kept().closer(was)) {
      printf("missed a growing self gap below the material thickness\n");
      bad++;
    }
  }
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
