// SPDX-License-Identifier: MIT OR Apache-2.0
// Bake a packed scene: bake SCENE OUT [steps per frame] [frames] [speed tol]
#include "../src/count.h"
#include "../src/cloth.h"
#include "../src/part.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
using namespace cloth;
template <class T> void get(std::ifstream &f, T *p, size_t n) {
  f.read((char *)p, n * sizeof(T));
  if (!f)
    throw std::runtime_error("short scene file");
}
int main(int argc, char **argv) try {
  if (argc < 3)
    return 2;
  std::ifstream f(argv[1], std::ios::binary);
  int h[5];
  double g[6], m[10];
  get(f, h, 5), get(f, g, 6), get(f, m, 10);
  Scene s;
  bool gas = false;
  double ambient = 101325;
  int n = h[0], frames = h[4];
  s.cloth = h[1];
  s.bodyThickness = g[1], s.bodyFriction = g[2];
  s.gravity = {g[3], g[4], g[5]};
  s.fabrics = {{.density = m[0], .warp = m[1], .weft = m[2], .shear = m[3], .bendWarp = m[4], .bendWeft = m[9] > 0 ? m[9] : m[4],
                .flat = getenv("FLAT") != nullptr, .friction = m[5], .thickness = m[6], .drag = m[7], .damping = m[8]}};
  s.rest.resize(n), s.pinned.resize(s.cloth), s.sheet.resize(h[2]);
  s.grain.resize(h[2]), s.body.resize(h[3]);
  get(f, s.rest.data(), n), get(f, s.pinned.data(), s.cloth);
  get(f, s.sheet.data(), h[2]), get(f, s.grain.data(), h[2]);
  get(f, s.body.data(), h[3]);
  std::vector<std::vector<V3>> path(frames, std::vector<V3>(n));
  std::vector<int> held;
  for (int i = 0; i < n; i++)
    if (i >= s.cloth || s.pinned[i])
      held.push_back(i);
  std::vector<V3> part(held.size());
  for (auto &p : path) {
    get(f, part.data(), part.size());
    for (size_t i = 0; i < held.size(); i++)
      p[held[i]] = part[i];
  }
  // Settings by name behind the numbers.
  std::vector<std::pair<double, V3>> gusts, pushes, falls;
  std::map<double, std::vector<int>> stiffer;
  for (std::string key; f >> key;) {
    auto &cloth = s.fabrics[0];
    std::string rest;
    std::getline(f, rest);
    std::istringstream in(rest);
    double v = 0;
    if (key == "wind" || key == "push" || key == "gravity") { // frame x y z, holds from there on
      V3 w;
      in >> v >> w.x >> w.y >> w.z;
      if (!in)
        return printf("cannot read %s\n", key.c_str()), 1;
      (key == "wind" ? gusts : key == "push" ? pushes : falls).push_back({v, w});
      continue;
    }
    if (key == "seam") { // two cloth points
      std::array<int, 2> k;
      in >> k[0] >> k[1];
      if (!in)
        return printf("cannot read %s\n", key.c_str()), 1;
      s.seams.push_back(k);
      continue;
    }
    if (key == "stiffer") { // triangle, bending times
      double times;
      in >> v >> times;
      if (!in)
        return printf("cannot read %s\n", key.c_str()), 1;
      stiffer[times].push_back(int(v));
      continue;
    }
    in >> v;
    if (key == "sewing")
      s.sewing = v;
    else if (key == "linearity")
      cloth.linearity = v;
    else if (key == "load")
      cloth.load = v;
    else if (key == "air")
      s.air = v;
    else if (key == "pressure")
      s.loads[0].pressure = v;
    else if (key == "gas")
      gas = v != 0;
    else if (key == "ambient")
      ambient = v;
    else if (key == "flat")
      cloth.flat = v != 0;
    else
      return printf("unknown setting %s\n", key.c_str()), 1;
    if (!in)
      return printf("cannot read the value of %s:%s\n", key.c_str(), rest.c_str()), 1;
  }
  if (gas)
    s.loads[0].gas = ambient + s.loads[0].pressure;
  if (!stiffer.empty())
    s.fabric.assign(s.sheet.size(), 0);
  for (auto &[times, all] : stiffer) {
    auto k = s.fabrics[0];
    k.bendWarp *= times, k.bendWeft *= times;
    for (int t : all)
      s.fabric.at(t) = s.fabrics.size();
    s.fabrics.push_back(k);
  }
  int steps = argc > 3 ? atoi(argv[3]) : 4;
  if (argc > 4)
    frames = std::min(frames, atoi(argv[4]));
  Options o;
  if (argc > 5)
    o.speed = atof(argv[5]);
  if (getenv("CARD")) // 1 is the first, it cuts a frame by itself
    o.card = atoi(getenv("CARD")), steps = 1;
  if (getenv("LINEAR"))
    o.linear = atof(getenv("LINEAR"));
  if (getenv("SLIP"))
    o.slip = atof(getenv("SLIP"));
  if (getenv("PRESSURE"))
    o.pressure = atof(getenv("PRESSURE"));
  if (getenv("SLIPS"))
    o.slips = atof(getenv("SLIPS"));
  if (getenv("FRICTION"))
    s.bodyFriction = s.fabrics[0].friction = atof(getenv("FRICTION"));
  if (getenv("ORDER"))
    o.order = atoi(getenv("ORDER"));
  if (getenv("LOG"))
    o.log = atoi(getenv("LOG"));
  if (getenv("ROUNDS"))
    o.rounds = atoi(getenv("ROUNDS"));
  Team team(Team::processors());
  Team::Use use(&team);
  Parting parting(s); // the solver has its own order
  parting.along.assign(s.seams.size(), 0), parting.gone.assign(s.seams.size() + s.cloth + s.struts.size(), 0);
  const Scene now = parting.scene();
  Solver solver(now, o);
  std::ofstream out(argv[2], std::ios::binary);
  std::ofstream gave(std::string(argv[2]) + ".gave", std::ios::binary);
  auto save = [&](int frame) {
    // The body as it is drawn, and in a file of its own as it gave way.
    std::vector<float> x, y;
    auto p = parting.spread(solver.position());
    p.insert(p.end(), solver.position().begin() + s.cloth, solver.position().end());
    for (int i = 0; i < n; i++) {
      V3 q = i < s.cloth ? p[i] : path[frame][i];
      x.insert(x.end(), {float(q.x), float(q.y), float(q.z)});
      if (i >= s.cloth)
        y.insert(y.end(), {float(p[i].x), float(p[i].y), float(p[i].z)});
    }
    out.write((char *)x.data(), x.size() * 4), out.flush();
    gave.write((char *)y.data(), y.size() * 4), gave.flush();
  };
  int checked = 0, bad = 0;
  const bool counts = !getenv("CHECK") || atoi(getenv("CHECK"));
  auto check = [&](int frame) {
    if (!counts)
      return;
    auto a = crossed(solver.position(), now.sheet, solver.skin());
    checked++;
    if (a[0] + a[1])
      bad++, printf("  crossed at frame %d: %d pairs of cloth and cloth, %d of cloth and skin\n", frame, a[0], a[1]);
  };
  save(0);
  auto t0 = std::chrono::steady_clock::now();
  setvbuf(stdout, nullptr, _IOLBF, 1 << 12);
  puts("frame seconds newton linear searches pairs contacts gap_mm speed solved/parts "
       "| search near assemble linear | friction off | passes solves repeated patches setup | local");
  int first = 1;
  if (auto from = getenv("FROM")) { // a state file, holds its frame
    std::ifstream in(from, std::ios::binary);
    get(in, &first, 1), solver.load(in);
  }
  check(first - 1);
  int every = getenv("STATE") ? atoi(getenv("STATE")) : 0;
  for (int k = first; k < frames; k++) {
    if (every && k % every == 0) {
      std::ofstream to(std::string(argv[2]) + ".state" + std::to_string(k), std::ios::binary);
      to.write((char *)&k, 4), solver.save(to);
    }
    Report a;
    a.gap = 1;
    int solved = 0, parts = 0;
    for (int j = 1; j <= steps; j++) {
      auto x = path[k];
      for (int i = 0; i < n; i++)
        x[i] = path[k - 1][i] + (path[k][i] - path[k - 1][i]) * (double(j) / steps);
      for (auto &g : gusts)
        if (g.first <= k + 1)
          solver.wind() = g.second;
      for (auto &g : falls)
        if (g.first <= k + 1)
          solver.gravity() = g.second;
      for (auto &g : pushes)
        if (g.first <= k + 1)
          solver.loads()[0].push = g.second;
      auto r = solver.step(1 / (g[0] * steps), parting.pick(x));
      a.friction = std::max(a.friction, r.friction), a.newton += r.newton, a.linear += r.linear, a.searches += r.searches;
      a.pairs = r.pairs, a.contacts = r.contacts;
      a.gap = std::min(a.gap, r.gap);
      a.tSearch += r.tSearch, a.tNear += r.tNear;
      a.tAssemble += r.tAssemble, a.tLinear += r.tLinear, a.tSetup += r.tSetup;
      a.solves += r.solves, a.again += r.again, a.patches += r.patches, a.passes += r.passes, a.local += r.local;
      solved += r.solved ? r.parts : r.parts - std::max(1, r.unfinished), parts += r.parts;
      if (!r.arrived) {
        printf("frame %d: a body could not reach its place\n", k + 1);
        return 1;
      }
    }
    solver.finish(1. / g[0]);
    double v = 0;
    for (int i = 0; i < s.cloth; i++)
      v = std::max(v, norm(solver.velocity()[i]));
    printf("%d %.2f %d %d %d %d %d %.4f %.4f %d/%d | %.2f %.2f %.2f %.2f | %.2f | %d %d %d %d %.2f | %d\n", k + 1,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
           a.newton, a.linear, a.searches, a.pairs, a.contacts, a.gap * 1e3, v,
           solved, parts, a.tSearch, a.tNear, a.tAssemble, a.tLinear, a.friction, a.passes, a.solves, a.again,
           a.patches, a.tSetup, a.local);
    fflush(stdout);
    save(k), check(k);
  }
  printf("cloth crosses itself or what holds it in %d of %d frames\n", bad, checked);
} catch (std::exception &e) {
  printf("stopped: %s\n", e.what());
  return 1;
}
