// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world/runtime.h"
#include "solvers/liquid/coupling.h"
#include "solvers/liquid/capacity.h"
#include "solvers/liquid/solve.h"
#include "solvers/rigid/solver.h"
#include "solvers/dust/powder.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace physika::world;
#define require(ok) require_at((ok), __LINE__)
static void require_at(bool ok, int line) {
  if (!ok)
    throw std::runtime_error("World invariant failed at line " + std::to_string(line));
}
template <class F> static void refuses(const std::string &code, F f) {
  try {
    f();
  } catch (const Error &e) {
    if (e.code == code)
      return;
    throw;
  }
  throw std::runtime_error("Expected " + code);
}
static Intent scene(std::filesystem::path path = ".") {
  auto read = [&](const char *name) {
    std::ifstream file(path / name, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  vsim::Directory dir{path};
  return vsim::load(read("manifest.json"), read("scene.json"), [&](auto &b, void *p) { dir.read(b, p); });
}

static void graph() {
  Declaration a, b, c;
  a.owns.push_back({"a", {column("P", PUBLISHED)}});
  b.owns.push_back({"b", {column("P", PUBLISHED)}});
  c.owns.push_back({"c", {column("P", PUBLISHED)}});
  a.reads.push_back({"b", "P"});
  b.reads.push_back({"c", "P"});
  require(schedule({a, b, c}) == std::vector<size_t>({2, 1, 0}));
  refuses("world.writers", [&] { schedule({a, b, c, c}); });
  refuses("world.missing_input", [&] { schedule({a, b}); });
  c.reads.push_back({"a", "P"});
  try {
    schedule({a, b, c});
  } catch (const Error &e) {
    require(e.code == "world.cycle" && std::strstr(e.what(), "a -> b -> c -> a"));
    return;
  }
  throw std::runtime_error("Accepted a cycle");
}

static void admission() {
  World world({1, 0, 0, 0, 0});
  auto in = scene();
  in.initial.at("pieces").get<uint32_t>("rigid.order")[1] = 0;
  refuses("rigid.invalid", [&] { world.load(std::move(in)); });
  World small({1, 2, 65536, 0, 0});
  refuses("world.memory", [&] { small.load(scene()); });
  world.load(scene());
  refuses("world.tick", [&] { world.advance(3, {}); });
  refuses("world.generation", [&] { world.lease(1); });
  refuses("world.lease", [&] { world.release(1, 0); });
}

static void joint_inputs() {
  auto reject = [](const char *name, int width, int index, float value) {
    auto in = scene("../joints.vsim");
    in.initial.at("links").get<float>(name, width)[index] = value;
    World world({1, 0, 0, 0, 0});
    refuses("rigid.invalid", [&] { world.load(std::move(in)); });
  };
  auto extreme = scene("../joints.vsim");
  extreme.initial.at("links").get<float>("rigid.limit3", 4)[0] = -1.e12f;
  try {
    World world({1, 0, 0, 0, 0});
    world.load(std::move(extreme));
    throw std::runtime_error("Accepted out-of-range joint limit");
  } catch (const Error &e) {
    require(e.code == "rigid.invalid" && e.path == "rigid.limit3" && !e.target.empty());
    require(e.fix.find("1e9") != std::string::npos);
  }
  reject("frame_b_orient", 4, 3, 0);
  reject("distance_limits", 2, 0, -1);
  reject("distance_limits", 2, 1, .5f);
  reject("swing_limits", 2, 4, 3.2f);
  reject("twist_limits", 2, 4, .6f);
  reject("linear_target", 3, 18, INFINITY);
  reject("angular_target", 3, 18, NAN);

  // A 1 kg body moving outward at 2 m/s and sideways at 5 m/s.
  // The distance reaction uses the axis before position correction.
  auto in = scene("../joints.vsim");
  auto &links = in.initial.at("links");
  links.get<float>("break_force")[0] = 100;
  auto v = in.initial.at("pieces").get<float>("v", 3);
  v[0] = 2;
  v[1] = 5;
  World world({1, 1, 0, 0, 0});
  world.load(std::move(in));
  Callbacks cb;
  cb.sample = [](const Generation &g) {
    if (g.tick.k) {
      auto &events = g.tables.at("events");
      require(events.count() == 1);
      auto j = events.get<float>("linear_impulse", 3);
      // Material ordering puts the static support at events.b.
      require(*events.get<Id>("b") == g.tables.at("pieces").get<Id>("id")[1]);
      require(std::abs(j[0] - 2) < 1.e-5f && j[1] == 0 && j[2] == 0);
    }
    return true;
  };
  require(world.advance(1, cb));
}

static bool skipped(const Generation &g) {
  return std::any_of(g.warnings.begin(), g.warnings.end(), [](auto &w) {
    return w.find("Metal or Vulkan GPU") != std::string::npos;
  });
}

static Stream add_effects(Intent &in) {
  in.streams.assign({{"debris", "chips", "debris"}});
  auto chip_stream = in.streams.find({"debris", "chips", "debris"});
  in.records.push_back({"debris", "chips", "concrete", {"A"}, {{"amount", 1}}});
  in.records.push_back(
      {"smoke", "cloud", "concrete_dust", {"A"}, {{"amount", 1}, {"voxel", .1f}, {"turbulence", .68f}},
       {{"area", .18f}, {"life", 2.6f}, {"fall", .16f}}});
  in.grids.push_back({"dust.0", .1f, {{column("density", BOTH), FieldClass::fog}, {column("vel", BOTH), FieldClass::vector}}});
  return chip_stream;
}

// A weak seam fails under gravity but a parallel weld still holds the
// panel. Compare a compound column with an axis-locked wall panel, which
// uses separate constraints. Neither failure exposes a new surface.
static void held_seam(bool wall, bool separate_support = false, bool release = false) {
  auto in = scene();
  auto &pieces = in.initial.at("pieces");
  pieces.get<float>("P", 3)[5] -= 1;
  if (wall) pieces.get<uint32_t>("rigid.locks")[0] = 1;
  auto &links = in.initial.at("links");
  auto duplicate_last = [&](Table &table) {
    auto row = table.count();
    table.reserve(row + 1);
    table.resize(row + 1);
    for (size_t i = 0; i < table.schema().columns.size(); ++i) {
      auto n = table.schema().columns[i].stride();
      auto p = static_cast<char *>(table.data(i)) + row * n;
      std::memcpy(p, p - n, n);
    }
    table.get<Id>("id")[row]++;
    table.get<uint32_t>("rigid.order")[row] = row;
    in.schemas.at(table.schema().name).capacity = row + 1;
  };
  duplicate_last(links);
  for (auto &span : in.lineage)
    if (span.first == links.get<Id>("id")[0]) ++span.count;
  if (separate_support) {
    duplicate_last(pieces);
    pieces.get<float>("P", 3)[6] += 1;
    links.get<Id>("b")[1] = pieces.get<Id>("id")[2];
  }
  links.get<float>("area")[0] = .5f;
  links.get<float>("break_force")[0] = 0;
  if (release) in.substeps = 1;
  links.get<float>("break_force")[1] = release ? 5 : 1000;
  add_effects(in);
  World world({1, 1, 0, 0, 0});
  world.load(std::move(in));
  Callbacks cb;
  cb.sample = [release](const Generation &g) {
    auto broken = g.tables.at("links").get<int64_t>("broken");
    if (release && g.tick.k == 2) {
      require(broken[0] == 1 && broken[1] == 2);
      auto &events = g.tables.at("events");
      unsigned openings = 0;
      for (uint32_t i = 0; i < events.count(); ++i)
        if (events.get<Id>("link")[i] && events.get<uint8_t>("rigid.emit")[i]) ++openings;
      require(openings == 2);
      return true;
    }
    require(broken[0] == (g.tick.k ? 1 : -1) && broken[1] == -1);
    auto &events = g.tables.at("events");
    require(g.tick.k != 1 || events.count());
    for (uint32_t i = 0; i < events.count(); ++i)
      require(!events.get<uint8_t>("rigid.emit")[i]);
    require(!g.tables.at("debris").count());
    require(!g.grids.at("dust.0").values.count());
    return true;
  };
  require(world.advance(2, cb));
}

static std::vector<Hash> effects(bool preallocated, bool trails_only=false) {
  std::vector<Hash> hashes;
  auto in = scene();
  auto &pieces = in.initial.at("pieces");
  auto &links = in.initial.at("links");
  // Allocation order need not equal creation order.
  std::swap(pieces.get<uint32_t>("rigid.order")[0], pieces.get<uint32_t>("rigid.order")[1]);
  auto id = pieces.get<Id>("id")[0];
  *links.get<float>("break_force") = INFINITY;
  *links.get<uint32_t>("type") = uint32_t(Link::glue);
  *links.get<float>("area") = .5f;
  *in.initial.at("materials").get<float>("strength") = 18;
  auto chip_stream = add_effects(in);
  if (trails_only) in.records.back().profile.at("area")=0;
  if (preallocated) {
    in.schemas.at("debris").capacity = 64;
    in.grids.front().capacity = 128;
  }
  World world({1, 1, 0, 0, 0});
  world.load(std::move(in));
  Callbacks cb;
  int samples = 0;
  bool gas = true;
  cb.sample = [&](const Generation &g) {
    if (!g.tick.k) gas = !skipped(g);
    require(g.tick.k == samples++ && g.serial == uint64_t(samples));
    auto &links = g.tables.at("links");
    require(*links.get<float>("break_force") == 9);
    require(*links.get<int64_t>("broken") == (!g.tick.k ? -1 : 1));
    require(g.tables.at("pieces").get<Id>("id")[0] == id);
    require(g.births.size() == size_t(g.tick.k == 1));
    if (g.tick.k) {
      require(g.knot_h == 0 && g.tables.at("knots").count() == 1);
      require(*g.tables.at("knots").get<float>("frac") == .5f);
      auto &chips = g.tables.at("debris");
      require(chips.count() == 12 && *chips.get<int64_t>("rigid.first") == g.tick.k);
      for (uint32_t i = 0; i < chips.count(); ++i)
        require(chips.get<Id>("id")[i] == make_id(chip_stream, i));
      if (g.tick.k == 1) {
        auto &span = g.births.front();
        require(span.first == make_id(chip_stream, 0) && span.count == 12 &&
                span.parent == *links.get<Id>("id") && span.cause == Cause::break_emit);
      }
      auto &grid = g.grids.at("dust.0");
      for (auto table : {&chips, &grid.keys, &grid.values}) {
        size_t index = 0;
        for (auto &c : table->schema().columns)
          hashes.push_back(hash({table->data(index++), c.stride()*table->count()}));
      }
      // The passive unit cube stays centred at (0, 0, 2). Check every
      // fully interior voxel, leaving the cut cells at its surface alone.
      if (gas && !trails_only) {
        auto density = grid.values.get<float>("density");
        uint32_t interior = 0;
        for (uint32_t i = 0; i < grid.keys.count(); ++i) {
          auto key = grid.keys.get<int32_t>("keys", 3) + 3*i;
          for (int j = 0; j < 512; ++j) {
            if (std::abs(key[0]+j%8) > 3 || std::abs(key[1]+j/8%8) > 3 ||
                std::abs(key[2]+j/64-20) > 3) continue;
            ++interior;
            require(density[512*i+j] == 0);
          }
        }
        require(interior > 0);
      }
      if (trails_only && gas && g.tick.k==2) {
        auto density=grid.values.get<float>("density");
        require(grid.values.count() && std::any_of(density,density+grid.values.count(),
                                                    [](float x){return x>0;}));
      }
      if (!trails_only || g.tick.k==2)
        require((grid.keys.count() > 0) == gas && grid.values.count() == 512 * grid.keys.count());
      if (g.tick.k == 1) {
        auto &events = g.tables.at("events");
        require(events.count() && *events.get<Id>("link") == *links.get<Id>("id"));
      }
    }
    return true;
  };
  require(world.advance(2, cb) && samples == 3);
  return hashes;
}

static void retries() {
  struct Producer : Module {
    int attempts = 0;
    Declaration declare(const Intent &, const WorldInfo &) const override { return {}; }
    void init(Context &) override {}
    StepResult step(Context &ctx, const Tick &) override {
      auto &out = ctx.next;
      auto &t = out.tables.at("b");
      require(!t.count() && out.warnings.size() == 1 && out.births.empty());
      out.warnings.push_back("producer");
      out.births.emplace_back();
      t.resize(1);
      if (++attempts == 1)
        return {StepResult::refine, {}};
      require(ctx.subdivisions == 16);
      if (t.capacity() < 4) {
        Demand demand;
        demand.rows["b"] = 4;
        return {StepResult::overflow, demand};
      }
      t.resize(4);
      return {};
    }
    void checkpoint(Checkpoint &, Context *) override {}
  };
  auto in = scene();
  WorldInfo info{};
  Ledger ledger;
  Tables inputs;
  HostField field;
  Read read;
  Declaration d;
  d.owns.push_back({"b", {column("P", PUBLISHED)}, 3});
  for (uint64_t budget : {47, 48, 72}) {
    Generation out{};
    out.warnings.push_back("upstream");
    out.tables.try_emplace("b", d.owns.front());
    Context ctx{in,     info,  ledger, nullptr, out,
                inputs, field, read,   budget,  [](Table &t, uint32_t n) { t.reserve(n); },
                {}};
    // A previous trajectory is freed, replaced and reconciled again on
    // publication. A repeated reconciliation must never charge twice.
    ctx.charged = 16;
    ctx.account(0);
    require(ctx.remaining == budget + 16);
    refuses("world.memory", [&] { ctx.account(budget + 17); });
    ctx.account(16);
    ctx.account(16);
    require(ctx.remaining == budget);
    ctx.charged = 0;
    ctx.subdivisions = 8; // sampled plan overrides the manifest default
    Producer p;
    if (budget < 48) {
      refuses("world.memory", [&] { execute(p, d, ctx); });
      continue;
    }
    execute(p, d, ctx);
    require(ctx.subdivisions == 8);
    require(p.attempts == 3 && out.tables.at("b").capacity() == (budget == 48 ? 4u : 6u));
    require(out.births.size() == 1 && out.warnings.size() == 2);
  }
}

// The fixed-break fixture has cubes and identity local rotations. Run it in
// both host frames, including the off-origin anchor, without solver swizzles.
static void twins(bool coupled) {
  std::vector<float> reference, axes;
  std::vector<Id> identities;
  std::vector<LineageSpan> lineage;
  std::map<std::pair<int64_t, Key>, float> density;
  std::map<int64_t, double> total;
  for (Up up : {Up::Z, Up::Y}) {
    auto in = scene();
    physika::core::Frame to_host{Up::Z, up}, from_host{up, Up::Z};
    in.up = up;
    in.gravity = to_host.vector(in.gravity);
    auto rotate = [&](Table &table, const char *name) {
      auto p = table.get<float>(name, 3);
      for (uint32_t i = 0; i < table.count(); ++i, p += 3) {
        auto v = to_host.vector({p[0], p[1], p[2]});
        std::copy(v.begin(), v.end(), p);
      }
    };
    // The source fixture overlaps two cubes exactly. Separate them to avoid
    // an arbitrary contact normal when the weld breaks.
    in.initial.at("pieces").get<float>("P", 3)[5] += 2;
    // A rupture at the exact cube centre has six equally near escape faces.
    // Place the joint in the gap so the plume starts in free air.
    in.initial.at("links").get<float>("frame_b_P", 3)[2] -= 1;
    in.initial.at("links").get<float>("frame_a_P", 3)[2] += 1;
    in.initial.at("links").get<float>("rigid.anchor_P", 3)[2] += 1;
    rotate(in.initial.at("pieces"), "P");
    auto &links = in.initial.at("links");
    for (auto key : {"rigid.anchor_P", "frame_a_P", "frame_b_P"})
      rotate(links, key);
    add_effects(in);
    const float voxel = in.grids.front().h;
    if (!coupled) {
      in.records.pop_back();
      in.grids.clear();
    }
    auto births = in.lineage;
    World world({up == Up::Z ? 1u : 4u, 1, 0, 0, 0});
    world.load(std::move(in));
    bool gas = true;
    std::vector<float> motion, orientation, tolerance;
    std::vector<Id> ids;
    Callbacks cb;
    cb.sample = [&](const Generation &g) {
      auto &pieces = g.tables.at("pieces");
      require(*g.tables.at("links").get<int64_t>("broken") == (g.tick.k ? 1 : -1));
      births.insert(births.end(), g.births.begin(), g.births.end());
      // Reflection does not preserve the 8-cell sparse support at the
      // outer pressure boundary. After feedback, bound the difference in
      // one tick of surface travel to 0.1% of a voxel on these unit cubes.
      bool loaded = gas && coupled && g.tick.k>=2;
      float travel = .001f*voxel;
      for (uint32_t i = 0; i < pieces.count(); ++i) {
        ids.push_back(pieces.get<Id>("id")[i]);
        for (auto key : {"P", "v", "w"}) {
          auto p = pieces.get<float>(key, 3) + i * 3;
          auto v = from_host.vector({p[0], p[1], p[2]});
          motion.insert(motion.end(), v.begin(), v.end());
          tolerance.insert(tolerance.end(),3,!loaded ? 1e-6f :
                           key[0]=='P' ? travel : travel/g.tick.dt.seconds());
        }
        auto q = pieces.get<float>("orient", 4) + i * 4;
        auto r = from_host.rotation({q[0], q[1], q[2], q[3]});
        motion.insert(motion.end(), r.begin(), r.end());
        tolerance.insert(tolerance.end(),4,loaded ? travel : 1e-6f);
      }
      auto &chips = g.tables.at("debris");
      if (!g.tick.k) gas = coupled && !skipped(g);
      else require(chips.count() && (!coupled || (g.grids.at("dust.0").keys.count() > 0) == gas));
      for (uint32_t i = 0; i < chips.count(); ++i) {
        auto e = chips.get<float>("rigid.euler", 3) + 3*i;
        float a = std::cos(e[0]), b = std::sin(e[0]), c = std::cos(e[1]), d = std::sin(e[1]);
        float h = std::cos(e[2]), j = std::sin(e[2]);
        auto axis = from_host.vector({h*c, j*c, -d});
        auto thin = from_host.vector({h*d*a + j*b, j*d*a - h*b, c*a});
        orientation.insert(orientation.end(), axis.begin(), axis.end());
        orientation.insert(orientation.end(), thin.begin(), thin.end());
        auto p = chips.get<float>("P", 3) + 3*i;
        auto v = from_host.vector({p[0], p[1], p[2]});
        motion.insert(motion.end(), v.begin(), v.end());
        tolerance.insert(tolerance.end(),3,1e-6f);
      }
      if (!coupled) return true;
      auto &grid = g.grids.at("dust.0");
      auto values = grid.values.get<float>("density");
      for (uint32_t i = 0; i < grid.keys.count(); ++i) {
        auto p = grid.keys.get<int32_t>("keys",3) + 3*i;
        for (int j = 0; j < 512; ++j) {
          auto key = from_host.voxel({p[0]+j%8, p[1]+(j/8)%8, p[2]+j/64});
          if (up == Up::Z) total[g.tick.k] += values[512*i+j];
          density[{g.tick.k, key}] += (up == Up::Z ? 1 : -1) * values[512*i+j];
        }
      }
      return true;
    };
    require(world.advance(2, cb) && ids.size() == 6 && !births.empty());
    if (up == Up::Z) {
      reference = motion;
      axes = orientation;
      identities = ids;
      lineage = births;
    } else {
      require(reference.size() == motion.size());
      // Keep the local optical-depth check at emission. Turbulent transport
      // amplifies roundoff from changing axis order, so also bound the total
      // density error and the fraction redistributed across cells per tick.
      std::map<int64_t, double> drift, distance;
      for (auto &[cell, delta] : density) {
        auto tick = cell.first;
        if (tick <= 1) require(std::abs(delta) * voxel < 1.e-4f);
        drift[tick] += delta;
        distance[tick] += std::abs(delta);
      }
      for (auto [tick, error] : drift) {
        require(std::abs(error) <= total[tick] * 1.e-4);
        require(distance[tick] <= total[tick] * .02);
      }
      require(ids == identities && births.size() == lineage.size());
      require(!std::memcmp(births.data(), lineage.data(), births.size() * sizeof(LineageSpan)));
      for (size_t i = 0; i < motion.size(); ++i)
        require(std::abs(motion[i] - reference[i]) <= tolerance.at(i));
      require(orientation.size() == axes.size());
      for (size_t i = 0; i < axes.size(); ++i)
        require(std::abs(orientation[i] - axes[i]) <= 1e-5f);
    }
  }
}

// Fire along +X. A wide screen intercepts all rays to the offset box.
static void blast() {
  using namespace physika;
  enum class Motion { stationary, approach, retreat, rotating, closing_screen, opening_screen };
  auto shot = [](bool screen, float distance, float strength, bool welded=false,
                 float samples=16, Motion movement=Motion::stationary) {
    RigidSetup setup{};
    uint32_t rows[]{0,1,2};
    float zero[9]{};
    setup.rows=rows;
    setup.v=setup.w=zero;
    setup.settings.substeps=1;
    setup.settings.iterations=10;
    setup.settings.dt=.01f;
    setup.settings.time_scale=1;
    setup.settings.f1=2;
    auto box = [&](float x,float y,float width,bool active) {
      PieceSetup b{};
      b.id=setup.bodies.size()+1;
      b.active=active;
      b.mass=2;
      b.mask=1;
      b.xf={{x,y,0},{0,0,0,1},{1,1,1}};
      b.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.1f,width,width}});
      setup.bodies.push_back(std::move(b));
    };
    box(0,0,.1f,welded);
    box(movement==Motion::retreat ? distance+6 : distance,.35f,.5f,true);
    if (screen) box(1,movement==Motion::opening_screen ? 12 : 0,1,welded);
    if (welded) {
      LinkSetup weld{};
      weld.type="FIXED";
      weld.b=2;
      weld.nocoll=weld.enabled=weld.independent_limits=1;
      weld.xf.q[3]=1;
      setup.joints.push_back(weld);
    }
    rigid::Solver solver(std::move(setup),1);
    solver.begin_frame(0);
    dust::XYZ j{},m{};
    float intercepted=0;
    rigid::Solver::Front wave{0,{},strength,1,0,{}};
    auto prior=solver.blast_poses();
    if (movement==Motion::rotating) prior[1].rotation={0,0,.70710678f,.70710678f};
    if (movement==Motion::approach) prior[1].center[0]+=6;
    if (movement==Motion::retreat) prior[1].center[0]-=6;
    if (movement==Motion::closing_screen) prior[2].center[1]=12;
    if (movement==Motion::opening_screen) prior[2].center[1]=0;
    solver.blast(wave,prior,0,distance+1,[&](size_t piece,float d,dust::XYZ impulse,dust::XYZ moment) {
      require(piece!=0);
      if (piece==2) intercepted+=impulse[0];
      if (piece!=1) return;
      require(d>=distance-(movement==Motion::rotating ? .51f : .101f));
      for (int k=0;k<3;++k) {
        j[k]+=impulse[k];
        m[k]+=moment[k];
      }
    },samples);
    if (screen && movement==Motion::stationary) require(intercepted>0);
    if (movement==Motion::rotating) require(std::abs(j[1])>.1f);
    solver.pressure(1,{},{},0,0,j,m);
    auto motion=solver.motion(1,-1);
    for (int k=0;k<3;++k) require(std::abs(2*motion.v[k]-j[k])<1.e-5f);
    if ((screen && movement==Motion::stationary) || !strength || movement==Motion::retreat) {
      require(motion.v==dust::XYZ{} && motion.w==dust::XYZ{});
    } else {
      require(j[0]>0);
      if (distance<=4 && movement==Motion::stationary) require(m[2]>0 && motion.w[2]>0);
      require(std::abs(motion.w[2]*2*(.25f+.01f)/3-m[2])<1.e-4f);
    }
    return j[0];
  };
  require(shot(false,2,100)>shot(false,4,100));
  require(shot(true,2,100)==0);
  require(shot(true,2,100,true)==0);
  require(shot(false,2,0)==0);
  require(shot(false,2,100,false,16,Motion::rotating)>0);
  require(shot(false,2,100,false,16,Motion::approach)>0);
  require(shot(false,2,100,false,16,Motion::retreat)==0);
  // Both shields are clear at interception. Testing only at launch
  // or only at the end of the interval fails one of the two shots.
  require(shot(true,2,100,false,16,Motion::opening_screen)>0);
  require(shot(true,2,100,false,16,Motion::closing_screen)>0);
  // A distant square subtends less than one of the former global rays.
  // Normal incidence approaches projected area / (4 pi r^2).
  double previous=1;
  for (float n:{4.f,16.f,64.f}) {
    float j=shot(false,100,10000,false,n);
    std::cout << "blast_Ns " << n << " " << j << std::endl;
    double error=std::abs(j*4*3.141592653589793-1);
    require(error<previous);
    previous=error;
  }
  require(previous<.02);
  // An enclosing rod spends the whole front before angular refinement.
  for (bool compound:{false,true}) {
    RigidSetup setup{};
    uint32_t rows[]={0,1};
    float zero[6]{};
    setup.rows=rows;
    setup.v=setup.w=zero;
    setup.settings.substeps=setup.settings.iterations=setup.settings.f1=1;
    setup.settings.dt=.01f;
    setup.settings.time_scale=1;
    for (unsigned i=0;i<2;++i) {
      PieceSetup b{};
      b.id=i+1;
      b.mass=1;
      b.mask=1;
      b.xf={{0,0,0},{0,0,0,1},{1,1,1}};
      b.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.001f,.001f,1}});
      if (compound && i==1) {
        b.children=std::make_unique<std::vector<PieceSetup>>();
        for (float z:{0.f,3.f}) {
          PieceSetup child{};
          child.xf=b.xf;
          child.xf.p[2]=z;
          child.shape=b.shape;
          b.children->push_back(std::move(child));
        }
        b.shape=std::make_shared<CollisionShape>(CollisionShape{"COMPOUND",{}});
      }
      setup.bodies.push_back(std::move(b));
    }
    rigid::Solver solver(std::move(setup),1);
    solver.begin_frame(0);
    rigid::Solver::Front trapped{0,{},1,1,0,{}};
    require(!solver.blast(trapped,solver.blast_poses(),0,.25,
                          [](auto...){ require(false); },16,4096,8192));
  }
}

static void attachment(bool hinged, bool damped = false) {
  using namespace physika;
  RigidSetup setup{};
  uint32_t rows[]{0};
  float zero[3]{};
  setup.rows=rows;
  setup.v=setup.w=zero;
  setup.settings.substeps=setup.settings.f1=1;
  setup.settings.iterations=10;
  setup.settings.dt=damped ? 1.f/420 : .01f;
  setup.settings.time_scale=1;
  PieceSetup b{};
  if (damped) b.ang_damp=1;
  b.id=42;
  if (hinged) b.locks=7 | 8 | 16;
  b.active=true;
  b.mass=2;
  b.mask=1;
  b.xf={{hinged ? 1e8f : 3.f,0,0},{0,0,0,1},{1,1,1}};
  b.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{1,1,1}});
  setup.bodies.push_back(std::move(b));
  rigid::Solver solver(std::move(setup),1);
  solver.begin_frame(0);
  dust::XYZ edge{1,0,0};
  solver.step(0,0,{},0,[&](rigid::Solver &live) {
    try {
      live.react(0,edge,{0,3e9f,0});
      require(false);
    } catch (const std::invalid_argument &) {}
    require(live.anchor(0,edge).velocity == dust::XYZ{});
    if (hinged) {
      // An upright hinge constrains translation and leaves only yaw.
      auto a=live.anchor(0,edge,{1e8f,0,0});
      require(a.position[0]==1);
      live.react(0,edge,{0,-2,0});
      return;
    }
    // One kg of fabric moving at 3 m/s attaches to the centre of a 2 kg box.
    auto a=live.anchor(0,{});
    float j=(a.velocity[1]-3)/(1+a.mobility[1][1]);
    live.react(0,{},{0,j,0});
    require(std::abs(3+j-1)<1e-6f && std::abs(live.anchor(0,{}).velocity[1]-1)<1e-6f);
    // A second link pulls at the edge. Izz = 4/3, r = 1.
    a=live.anchor(0,edge);
    require(a.position[0]==4 && std::abs(a.mobility[1][1]-1.25f)<1e-5f);
    live.react(0,edge,{0,-2,0});
    auto after=live.anchor(0,edge);
    require(std::abs(after.velocity[1]-a.velocity[1]-2*a.mobility[1][1])<1e-5f);
    auto m=live.motion(0,-1);
    require(std::abs(m.v[1]-2)<1e-5f && std::abs(m.w[2]-1.5f)<1e-5f);
  });
  if (damped) {
    require(solver.motion(0,-1).w == dust::XYZ{});
  } else if (hinged) {
    auto m=solver.motion(0,-1);
    require(std::abs(m.v[1])<1e-5f && std::abs(m.w[2]-1.5f)<1e-5f);
    require(solver.anchor(0,edge).position[1]>.014f);
  } else {
    require(solver.anchor(0,edge).position[1]>.03f);
  }
}

// Run just the rigid producer of a water tick. The next liquid boundary
// needs the new triangles and their IDs before it queries the pose ring.
static void wet_fracture() {
  auto in=scene();
  in.substeps=4;
  in.initial.at("links").resize(0);
  auto &body=in.initial.at("pieces");
  body.get<float>("P",3)[2]=3.001f;
  body.get<float>("v",3)[2]=-6;
  body.get<float>("mass")[0]=1000;
  // The supporting box moves under gravity and the incoming blow.
  // After the sweep is rebuilt its pose must match the new origin used
  // to bound correction queries, even though its own shape is unchanged.
  body.get<uint8_t>("rigid.dynamic")[1]=body.get<uint8_t>("rigid.active")[1]=1;
  body.get<float>("mass")[1]=10000;
  auto root=body.get<Id>("id")[0];
  auto input=[&](TableDecl t) -> Table& {
    auto &table=in.initial.try_emplace(t.name,t).first->second;
    table.resize(t.capacity);
    return table;
  };
  auto &src=input({"impact.sources",{{"id",Type::u64},{"minimum",Type::f32},{"stress",Type::f32},
                  {"work",Type::f32},{"seed",Type::u32},{"points",Type::u32},{"faces",Type::u32}},1});
  src.get<Id>("id")[0]=root;
  src.get<float>("minimum")[0]=.25f;
  src.get<float>("stress")[0]=5.e5f;
  src.get<float>("work")[0]=25;
  src.get<uint32_t>("seed")[0]=7;
  src.get<uint32_t>("points")[0]=8;
  src.get<uint32_t>("faces")[0]=12;
  auto &p=input({"impact.points",{{"P",Type::f32,3}},8});
  for(int i=0;i<8;++i) for(int a=0;a<3;++a)
    p.get<float>("P",3)[3*i+a]=(i>>a)&1 ? .5f:-.5f;
  auto &f=input({"impact.triangles",{{"vertices",Type::u32,3}},12});
  uint32_t tris[]={0,2,3,0,3,1,4,5,7,4,7,6,0,1,5,0,5,4,
                   2,6,7,2,7,3,0,4,6,0,6,2,1,3,7,1,7,5};
  std::copy_n(tris,36,f.get<uint32_t>("vertices",3));
  auto schema=[&](TableDecl t){ in.schemas.emplace(t.name,t); };
  schema({"impact.births",{{"id",Type::u64},{"parent",Type::u64},{"mass",Type::f32},
                            {"points",Type::u32},{"faces",Type::u32}}});
  schema({"impact.vertices",{{"P",Type::f32,3}}});
  schema({"impact.faces",{{"vertices",Type::u32,3},{"source",Type::i32}}});
  schema({"impact.poses",{{"id",Type::u64},{"P",Type::f32,3},{"orient",Type::f32,4}}});
  schema({"impact.motion",{{"id",Type::u64},{"P",Type::f32,3},{"orient",Type::f32,4},{"frac",Type::f32}}});
  auto &water=in.records.emplace_back();
  water.kind="liquid";
  water.parameters["voxel"]=.05;
  std::vector<std::unique_ptr<Module>> modules;
  add_modules(modules,in,false);
  auto &rigid=*modules.front();
  WorldInfo info{1,1,0,0,0};
  Ledger ledger;
  ledger.commit(in.lineage);
  auto decl=rigid.declare(in,info);
  rigid.admit(in);
  Generation start{},end{};
  for(auto &t:decl.owns) {
    start.tables.try_emplace(t.name,t);
    end.tables.try_emplace(t.name,t);
    if(in.initial.count(t.name)) start.tables.at(t.name)=std::move(in.initial.at(t.name));
  }
  Tables inputs;
  HostField host;
  Read read;
  auto context=[&](Generation &g,Generation *prev) {
    g.tick=in.clock.at(prev ? 1:0);
    return Context{in,info,ledger,prev,g,inputs,host,read,1ull<<30,
                   [](Table &t,uint32_t n){t.reserve(n);},{}};
  };
  auto init=context(start,nullptr);
  rigid.init(init);
  auto ctx=context(end,&start);
  rigid.step(ctx,end.tick);
  uint32_t early=0,boundary=0,step=0;
  float z=0;
  while(rigid.drift(ctx,end.tick)) {
    auto &births=end.tables.at("impact.births");
    ++step;
    if(births.count()>early) {
      z=end.tables.at("pieces").get<float>("P",3)[5];
      boundary=step;
    }
    if(!births.count()) continue;
    require(end.tables.at("impact.poses").count()>=2);
    require(end.tables.at("impact.vertices").count() && end.tables.at("impact.faces").count());
    early=births.count();
  }
  auto &all=end.tables.at("impact.births");
  require(all.count()>=2 && all.count()==end.births.size());
  require(early>=2);
  auto &knots=end.tables.at("knots");
  require(z==knots.get<float>("P",3)[3*(in.substeps-1+boundary-1)+2]);
  for(uint32_t i=0;i<all.count();++i)
    require(all.get<Id>("id")[i]==make_id(stream(root),ledger.next(stream(root))+i));
}

// The second mass is dry. A pressure increment on the first must see
// both inertias, even if the other end of the link has no wet faces.
static void linked_water(physika::gpu::Device &device,const std::string &kind,bool ground,bool reverse) {
  using namespace physika;
  RigidSetup setup{};
  uint32_t rows[]={0,1,2,3};
  float zeros[12]{};
  setup.rows=rows;
  setup.v=setup.w=zeros;
  setup.settings.substeps=setup.settings.f1=1;
  setup.settings.dt=.01f;
  setup.settings.iterations=64;
  setup.settings.time_scale=1;
  bool child=kind=="child" || kind=="follow";
  for(int i=0;i<(child ? 4:3);++i) {
    PieceSetup p{};
    p.id=i+1;
    p.active=i<2;
    if(i>=2 && (kind=="key" || child)) {
      p.kinematic=1;
      p.samples=std::make_unique<PieceSetup::Track>();
      p.samples->animated={1,1};
      p.samples->track[0]={{float(2*i),0,0},{0,0,0,1},{1,1,1}};
      p.samples->track[1]={{2*i+.01f,0,0},{0,0,0,1},{1,1,1}};
      if(kind=="follow") {
        p.parent=i-1;
        for(auto &pose:p.samples->relative) pose={{2,0,0},{0,0,0,1},{1,1,1}};
      } else if(child && i==2) {
        p.parent=3;
        for(auto &pose:p.samples->relative) pose={{-2,0,0},{0,0,0,1},{1,1,1}};
      }
    }
    p.mass=i==1 ? 3:1;
    p.mask=1;
    p.xf={{float(i)*2,0,0},{0,0,0,1},{1,1,1}};
    p.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.5f,.5f,.5f}});
    setup.bodies.push_back(std::move(p));
  }
  auto add=[&](unsigned i,std::string type) {
    LinkSetup joint{};
    joint.a=i+reverse;
    joint.b=i+!reverse;
    joint.type=type;
    joint.enabled=joint.nocoll=1;
    joint.xf={{2.f*i+1,0,0},{0,0,0,1},{1,1,1}};
    if(type=="slider" || type=="piston") {
      joint.type=type=="slider" ? "SLIDER":"PISTON";
      joint.xf.q[2]=joint.xf.q[3]=std::sqrt(.5f); // slide along Y
    }
    if(type=="GENERIC" || type=="GENERIC_SPRING") joint.axes[0].hi=0;
    if(type=="CONE_TWIST") {
      joint.swing[0]=.001f; // inside Jolt's half-degree lock
      if(ground && !reverse) {
        joint.local_frames=true;
        joint.frame_b={{-1,0,0},{0,0,.38268343f,.92387953f},{1,1,1}};
      }
      joint.swing[1]=1;
      joint.twist[0]=-1;
      joint.twist[1]=1;
      if(ground && reverse) {
        joint.local_frames=true;
        joint.xf.p[0]=-1;
        joint.frame_b={{1,0,0},{.14943813f,0,0,.98877108f},{1,1,1}};
        joint.twist[0]=joint.twist[1]=.3f;
      }
    }
    if(type=="taut" || type=="slack" || type=="shorten" || type=="rod") {
      joint.type="DISTANCE";
      joint.local_frames=true;
      joint.xf=joint.frame_b={{0,0,0},{0,0,0,1},{1,1,1}};
      joint.distance[0]=type=="rod" ? 2:0;
      joint.distance[1]=type=="slack" ? 3:2;
    }
    setup.joints.push_back(joint);
  };
  if(kind!="follow") add(0,kind=="key" || child ? "FIXED":kind);
  if(ground) add(1,"FIXED");
  rigid::Solver solver(std::move(setup),1);
  solver.begin_frame(0);
  solver.prepare_water(0);
  std::vector<liquid::Mobility> bodies;
  for(int i=0;i<3;++i) bodies.push_back(solver.mobility(i));
  require(bodies[0].group!=bodies[1].group);
  if(kind=="follow") {
    solver.pressure(1,{},{},0,0,{3,0,0},{});
    solver.step(0,0,{},0,[](rigid::Solver &live) {
      for(int i=1;i<=3;++i) require(std::abs(live.mobility(i).linear[0]-1)<5.e-5);
    });
    return;
  }
  if(kind=="CONE_TWIST" && ground) {
    liquid::Wrenches load(3),speed(3);
    if(reverse) load[0][3]=1;
    load[0][4]=load[0][5]=1;
    liquid::Response(bodies).apply(load,speed);
    if(reverse) require(std::abs(speed[0][3])<1.e-6);
    require(std::abs(speed[0][4]-(reverse ? 0:speed[0][3]))<1.e-6 && speed[0][5]>.1);
  }
  if(kind=="key" || child) {
    PressureLoad zero[3]{};
    auto movement=liquid::recoil(bodies,zero,std::vector<physika::smoke::Receiver>(3),1);
    for(int i=0;i<2;++i) require(std::abs(movement[i][0]-1)<5.e-5);
    solver.step(0,0,{},0);
    for(int i=0;i<2;++i) require(std::abs(solver.motion(i,-1).v[0]-movement[i][0])<1.e-4);
    return;
  }
  liquid::Joint chamber(1,bodies,1);
  double sign=(kind=="taut" || kind=="slack") ? -1:1;
  chamber.wall(0,0,0,sign,{});
  chamber.vent(0,1);
  chamber.rhs[0]=5;
  auto result=chamber.solve(1.e-10,device,{});
  bool loose=kind=="slack" || kind=="shorten" || kind=="SLIDER" || kind=="PISTON";
  require(std::abs(result.q[0]-(loose ? 2.5:ground ? 5.:4.))<1.e-7);
  for(int i=0;i<2;++i) {
    double speed=loose ? (i ? 0.:2.5) : ground ? 0.:1.;
    require(std::abs(result.velocity[i][0]-sign*speed)<1.e-7);
  }
  solver.pressure(0,{},{},0,0,{float(result.impulse[0][0]),0,0},{});
  solver.step(0,0,{},0);
  for(int i=0;i<2;++i)
    require(std::abs(solver.motion(i,-1).v[0]-result.velocity[i][0])<1.e-4);
}

// A vented cell presses a 1 kg gate. At either travel limit an inward
// impulse sees the fixed-wall load, while the opposite kick releases it.
static void travel_stop(physika::gpu::Device &device,bool hinge,bool upper,bool reverse,bool driven=false) {
  using namespace physika;
  RigidSetup setup{};
  uint32_t rows[]={0,1};
  float zeros[6]{};
  setup.rows=rows;
  setup.v=setup.w=zeros;
  setup.settings.substeps=setup.settings.f1=1;
  setup.settings.dt=.01f;
  setup.settings.iterations=64;
  setup.settings.time_scale=1;
  for(int i=0;i<2;++i) {
    PieceSetup p{};
    p.id=i+1;
    p.active=i==0;
    if(!i && driven) p.locks=32;
    else if(driven) {
      p.kinematic=1;
      p.samples=std::make_unique<PieceSetup::Track>();
      p.samples->animated={1,1};
      p.samples->track[0]={{2,0,0},{0,0,0,1},{1,1,1}};
      p.samples->track[1]={{2,0,0},{0,0,.005f,.9999875f},{1,1,1}};
    }
    p.mass=p.mask=1;
    p.xf={{2.f*i,0,0},{0,0,0,1},{1,1,1}};
    p.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.5f,.5f,.5f}});
    setup.bodies.push_back(std::move(p));
  }
  LinkSetup link{};
  link.a=reverse;
  link.b=!reverse;
  link.type=hinge ? "HINGE":"SLIDER";
  link.enabled=link.nocoll=1;
  link.xf={{0,0,0},{0,0,0,1},{1,1,1}};
  auto &axis=link.axes[hinge ? 5:0];
  axis.lo=upper ? -1:0;
  axis.hi=upper ? 0:1;
  setup.joints.push_back(link);
  rigid::Solver solver(std::move(setup),1);
  solver.begin_frame(0);
  solver.prepare_water(0);
  auto m=solver.mobility(0);
  // The anchor rotates into the stop at 1 rad/s. Z is independently
  // locked, so the pressure solve cannot restore the prescribed angle.
  if(driven) {
    bool closing=false;
    for(auto &r:m.supports) closing |= r.unilateral && r.deficit>.99;
    require(closing);
  }
  for(bool into:{true,false}) {
    // Jolt measures body 2 relative to body 1. A load at y=-1
    // about the hinge has the same sign as the force along X.
    double sign=(upper==reverse ? 1.:-1.)*(into ? 1.:-1.);
    liquid::Joint cell(1,{m},1);
    cell.wall(0,0,0,sign,{0.,hinge ? -1.:0.,0.});
    cell.vent(0,1);
    cell.rhs[0]=5;
    auto result=cell.solve(1.e-10,device,{});
    double mobility=into || driven ? 0.:(hinge ? m.inverseInertia[2][2]:m.inverseMass);
    double load=5./(1.+mobility);
    require(std::abs(result.q[0]-load)<1.e-6);
    require(std::abs(result.velocity[0][hinge ? 5:0]-sign*load*mobility)<1.e-6);
  }
}

static void pressure_order(physika::gpu::Device &device) {
  using namespace physika;
  core::Grid grid({"liquid",1,{},2});
  grid.resize(2);
  auto keys=static_cast<core::Key*>(grid.keys.data(0));
  keys[0]={-8,0,0};
  keys[1]={0,0,0};
  grid.rebuild();
  float data[4096]{},wet[1024]{};
  unsigned expected=0;
  for(int i=0;i<1024;++i) {
    wet[i]=(i%9!=0);
    expected+=unsigned(wet[i]);
  }
  liquid::ProjectionRows rows(grid,data,wet);
  require(rows.count==expected);
  // The nearest neighbours of a cell on a diagonal are on previous
  // diagonals. A lower-triangular sweep needn't wait on a whole x row.
  std::vector<unsigned> order(expected);
  for(unsigned i=0;i<1024;++i) {
    if(wet[i]) order.at(rows.index[i])=i;
    else require(rows.index[i]==core::absent);
  }
  unsigned prev=0;
  for(unsigned k=0;k<expected;++k) {
    auto i=order[k];
    require(rows.index[i]==k);
    unsigned depth=22*(i/512)+(i&7)+((i>>3)&7)+((i>>6)&7);
    require(depth>=prev);
    prev=depth;
  }
  // Five cells across a tile seam. q(x) = 1 + x, a unit vent at
  // either end, and net flux six on the right.
  std::fill(wet,wet+1024,0);
  for(int i:{6,7,512,513,514}) {
    wet[i]=1;
    data[4*i]=i==6 ? -1:1;
  }
  data[4*515]=-1;
  data[4*514+3]=6;
  liquid::ProjectionRows line(grid,data,wet);
  auto result=line.assemble({},1,nullptr,0).solve(1.e-10,device,{});
  int x=0;
  for(int i:{6,7,512,513,514}) require(std::abs(result.q[line.index[i]]-++x)<1.e-8);
}

static void pressure_cases(physika::gpu::Device &device) {
  device.warm(physika::liquid::liquidPressure());
  pressure_order(device);
  for(bool hinge:{false,true}) for(bool upper:{false,true}) for(bool reverse:{false,true})
    travel_stop(device,hinge,upper,reverse);
  travel_stop(device,true,true,false,true);
  for(auto kind:{"FIXED","POINT","HINGE","taut","shorten","slack","rod",
                 "slider","piston","SLIDER","PISTON","GENERIC","GENERIC_SPRING","CONE_TWIST"})
    for(bool ground:{false,true}) for(bool reverse:{false,true})
      linked_water(device,kind,ground,reverse);
  linked_water(device,"key",true,true);
  linked_water(device,"child",true,false);
  linked_water(device,"follow",false,false);
}

static void liquid_schema(Intent &in) {
  in.schemas["liquid.0"]={"liquid.0",{{"P",Type::f32,3,BOTH},{"v",Type::f32,3,BOTH},
    {"liquid.weight",Type::f32,1,BOTH},{"liquid.gas_volume",Type::f32,1,BOTH},{"liquid.age",Type::f32,1,BOTH},
    {"liquid.area",Type::f32,1,BOTH},{"liquid.phase",Type::u32,1,BOTH},{"liquid.id",Type::u64,1,BOTH}}};
}

// Measure the actual accessible fraction before the pressure threshold.
// Populate the complete distance stencil, including the back of a plate.
static void gap_entry(physika::gpu::Device &device) {
  using namespace physika::gpu;
  physika::liquid::warm_liquid(device);
  physika::liquid::Config config{2,512,0,512,1};
  std::vector<std::unique_ptr<Buffer>> buffers;
  Pages pages(physika::liquid::liquidBindings);
  auto input=[&](int slot,size_t bytes) {
    auto &b=buffers.emplace_back(device.allocate({bytes,Memory::upload}));
    pages[slot]=b->view();
    return std::memset(b->mapped(),0,bytes);
  };
  for(unsigned i=0;i<pages.size();i++) input(i,16);
  auto parameters=input(0,sizeof(config));
  std::memcpy(parameters,&config,sizeof(config));
  // A tile near lattice coordinate 32 exercises endpoint rounding.
  static_cast<int*>(input(1,12))[0]=32;
  static_cast<uint32_t*>(input(2,8))[0]=4*73856093u;
  auto mass=static_cast<uint32_t*>(input(5,512*11*4));
  input(27,512*11*4);
  auto distance=static_cast<float*>(input(12,512*4));
  auto normal=static_cast<float*>(input(13,512*3*4));
  std::fill_n(distance,512,1.22f);
  std::fill_n(static_cast<float*>(input(16,1728*4)),1728,1.f);
  for(int i:{6,7}) pages[i]=buffers.emplace_back(device.allocate({512*16}))->view();
  auto result=device.allocate({512*16,Memory::readback});
  Dispatch draw{"liquid_step",{4,1,1},pages};
  constexpr int centre=2+8*2+64*2;
  mass[11*centre+6]=512;
  mass[11*centre+10]=3*4096;
  struct Plane { float d,x,y=0,z=0; };
  auto fraction=[&](Plane a,Plane b=Plane{2,0},float backDepth=0,Plane bevel=Plane{-4,0}) {
    for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) {
      int i=centre+x+8*y+64*z;
      auto sample=[&](Plane p) { return p.d+x*p.x+y*p.y+z*p.z; };
      Plane back={-backDepth,-1};
      if(sample(bevel)>sample(back)) back=bevel;
      Plane left=backDepth>0 && sample(back)>sample(a) ? back:a;
      Plane p=sample(left)<sample(b) ? left:b;
      distance[i]=std::min(1.22f,sample(p));
      normal[3*i]=p.x;
      normal[3*i+1]=p.y;
      normal[3*i+2]=p.z;
    }
    device.wait(device.executor().run({{"gap",512,{draw,Barrier{},Copy{pages[6],result->view()}}}},
                                      device.completed(),0,{}).signal);
    float fill=static_cast<const float*>(result->mapped())[4*centre+3];
    require(fill>=512 && fill<32768);
    return mass[11*centre+6]/fill;
  };
  auto sweep=[&](auto geometry) {
    float last=geometry(-.001f);
    for(float d:{-1.e-6f,0.f,1.e-6f,.001f}) {
      float f=geometry(d);
      require(std::abs(f-last)<(d==0 || d==1.e-6f ? 3.e-6f:.0021f));
      last=f;
    }
  };
  sweep([&](float d){return fraction({.30f,1},{1+d,-1});});
  sweep([&](float d){return fraction({.30f,.8f,.6f},{.8f+d,-.8f,-.6f});});
  sweep([&](float d){return fraction({1+d,1},{.8f,-.8f,-.6f});});
  sweep([&](float d){return fraction({.75f+d,1},{.75f,0,.8f,.6f});});
  sweep([&](float d){return fraction({.5f,-.39f,std::sqrt(1-.39f*.39f)},{.91f+d,-.8f,0,.6f});});
  sweep([&](float d){return fraction({.8f+d,.8f,.6f});});
  sweep([&](float d){return fraction({.79f,.8f,.48f,.36f},{.79f+d,-.72f,std::sqrt(1-.72f*.72f)});});
  sweep([&](float d){return fraction({.5f,1},{1+d,0,1});});
  sweep([&](float d){
    float a=.785398163f+d, x=std::cos(a), y=std::sin(a);
    return fraction({.4f,x,y},{.4f,-y,x});
  });
  sweep([&](float d){
    float n=1/std::sqrt(3.f);
    return fraction({1.22f+d,n,n,n});
  });
  // Both endpoints are buried. Moving the back face past the
  // equidistant position must not remove the front face.
  sweep([&](float d){return fraction({.30f,1},{.30f,-1},1.7f+d);});
  sweep([&](float d){return fraction({.30f,1},{.30f,-1},1.65f,{-1.45f+d,-.8f,.6f});});
  // Independent axial walls clip separate hat marginals. The nearer
  // wall also covers one of the farther wall's transverse probes.
  require(std::abs(fraction({.15f,1},{.75f,0,1})-.43245f*.88955f)<1.e-6f);
  float boxes=1,plate=1;
  for(int k=0;k<20;k++) {
    float gap=.5f-.025f*k;
    float b=fraction({gap,1},{gap,-1});
    float p=fraction({.30f,1},{.99f-.01f*k,-1},.99f);
    require(b<=boxes && p<=plate+2.e-7f);
    boxes=b;
    plate=p;
  }
  // Half a hat on a single plane through the clearance. In the
  // narrow slit the two physical planes bound the remaining volume.
  require(std::abs(fraction({.22f,1})-.5f)<1.e-6f);
  float n=1/std::sqrt(2.f);
  require(std::abs(fraction({.22f,n,n})-.5f)<1.e-6f);
  require(std::abs(boxes-.049375f)<1.e-6f && fraction({.30f,1},{1.001f,-1})<.65f);
  // A full column between walls at ±.7 h has two marker layers
  // at ±.45 h with weight 1.4. Its .77 deposit must not draw
  // diffusive inflow from the free surface above it.
  mass[11*centre+6]=std::lround(.77f*32768);
  require(fraction({.7f,1},{.7f,-1})>.77f);
  config.op=3;
  std::memcpy(parameters,&config,sizeof(config));
  device.wait(device.executor().run({{"column",512,{draw,Barrier{},Copy{pages[7],result->view()}}}},
                                    device.completed(),0,{}).signal);
  require(static_cast<const float*>(result->mapped())[4*centre+3]==0);
  // Only the far corner sees this marker around a wall. Its density
  // sample is 1/16 of a quantum, but each face stencil transfers the
  // full 4096 quanta and so does the nearest-centre occupancy count.
  config.op=1;
  config.count=1;
  std::memcpy(parameters,&config,sizeof(config));
  float marker[]={34.5f,2+0x1p-14f,2.5f,0x1p-32f,2,3,4,0};
  std::memcpy(input(4,sizeof(marker)),marker,sizeof(marker));
  *static_cast<uint32_t*>(input(26,4))=0x7f000000;
  input(15,20);
  std::fill_n(mass,512*11,0u);
  auto counts=device.allocate({512*11*4,Memory::readback});
  auto flags=device.allocate({20,Memory::readback});
  draw.bindings=pages;
  device.wait(device.executor().run({{"deposit",1,{draw,Barrier{},Copy{pages[27],counts->view()},
                    Copy{pages[15],flags->view()}}}},device.completed(),0,{}).signal);
  auto q=static_cast<const uint32_t*>(counts->mapped());
  uint32_t sum[7]={};
  for(int i=0;i<512;i++) for(int a=0;a<7;a++) sum[a]+=q[11*i+a];
  for(int a=0;a<3;a++) require(sum[a+3]==4096 && sum[a]==4096u*(a+2));
  constexpr int farCorner=centre+1+8+64;
  require(sum[6]==0 && q[11*farCorner+10]==4096);
  // A pressure kick from other water in that cell cannot act on
  // this marker. The unrounded hat would give it an extra 1 m/s.
  config.op=6;
  config.receivers=1;
  config.density=1000;
  std::memcpy(parameters,&config,sizeof(config));
  for(int slot:{6,7,8}) input(slot,512*16);
  for(int slot:{10,11}) input(slot,512*4);
  for(int slot:{19,21}) input(slot,1728*4);
  static_cast<float*>(input(9,512*4))[farCorner]=65536;
  static_cast<uint32_t*>(input(15,20))[4]=1;
  draw.bindings=pages;
  auto returned=device.allocate({sizeof(marker),Memory::readback});
  device.wait(device.executor().run({{"gather",1,{draw,Barrier{},Copy{pages[4],returned->view()}}}},
                                    device.completed(),0,{}).signal);
  require(std::memcmp(marker,returned->mapped(),sizeof(marker))==0);
  require(*static_cast<const uint32_t*>(flags->mapped())==0);
}

// The final gap is narrower than two marker clearance layers. A drop
// cannot pressurise the whole gap just because its centre no longer fits.
enum class Squeeze { boxes, wall, drum, filled };
static void squeeze(std::shared_ptr<physika::gpu::Device> device,Squeeze test) {
  bool floor=test==Squeeze::wall, filled=test==Squeeze::filled;
  auto in=scene();
  in.clock=Clock({},{{1,Rational("1/48")}});
  in.substeps=5;
  in.gravity={};
  in.initial.at("links").resize(0);
  auto &body=in.initial.at("pieces");
  constexpr float speed=.425f, mass=30, h=.025f, shift=.0021f;
  in.prototypes.resize(2);
  for(int i=0;i<2;i++) {
    float sign=i ? 1:-1;
    Shape shape{"BOX",2,{.15f,.15f,.15f}};
    if(test==Squeeze::drum && !i) {
      shape={"CONVEX_HULL"};
      for(int k=0;k<16;k++) for(float z:{-.15f,.15f}) {
        float a=k*6.2831853f/16;
        shape.data.insert(shape.data.end(),{.15f*std::cos(a),.15f*std::sin(a),z});
      }
    }
    in.prototypes[i].collision=in.assets.insert(encode_shape(shape));
    body.get<uint32_t>("proto")[i]=i;
    body.get<uint8_t>("rigid.dynamic")[i]=body.get<uint8_t>("rigid.active")[i]=1;
    body.get<float>("mass")[i]=mass;
    auto p=body.get<float>("P",3)+3*i;
    p[0]=sign*.1635f+shift;
    p[1]=p[2]=0;
    body.get<float>("v",3)[3*i]=-sign*speed;
  }
  liquid_schema(in);
  auto &water=in.records.emplace_back();
  water.kind="liquid";
  water.parameters["voxel"]=h;
  water.profile={{"density",1000},{"viscosity",0}};
  water.liquidBounds=std::array<Vec3,2>{{{-1,-1,floor ? -.15f:-1.f},{1,1,1}}};
  water.closed=floor ? 16:0;
  water.whitewater.types=0;
  if(filled) water.liquidBoxes.push_back({{shift,0,0},{.017f,.1f,.1f},{},"GEOMETRY"});
  else water.liquidBoxes.push_back({{shift,.003f,floor ? -.1375f:.004f},{.003f,.003f,.003f},{},"GEOMETRY"});
  World world({1,1,2ull<<30,2ull<<30,0,nullptr,device});
  world.load(std::move(in));
  Callbacks cb;
  cb.sample=[&](const Generation &g) {
    if(!g.tick.k) return true;
    const auto &t=g.tables.at("liquid.0");
    auto v=t.get<float>("v",3), w=t.get<float>("liquid.weight");
    auto b=g.tables.at("pieces").get<float>("v",3);
    double kg=0, energy=0, momentum[3]={}, outflow=0;
    for(unsigned i=0;i<t.count();i++) {
      double m=w[i]*1000.*h*h*h/8;
      kg+=m;
      for(int a=0;a<3;a++) {
        double u=v[3*i+a];
        momentum[a]+=m*u;
        energy+=m*u*u;
        if(a!=0) outflow+=m*std::abs(u);
      }
    }
    require(std::abs(kg-(filled ? .17:27.e-6))<1.e-6*kg);
    // A filled gap must still discharge sideways and slow both bodies.
    if(filled) require(outflow>.01 && b[0]<speed && b[3]>-speed);
    for(int a=0;a<3;a++) {
      if(!floor || a!=2) require(std::abs(momentum[a]+mass*(b[a]+b[a+3]))<1.e-5);
      energy+=mass*(b[a]*b[a]+b[a+3]*b[a+3]);
    }
    require(.5*energy<=mass*speed*speed+1.e-5);
    return true;
  };
  require(world.advance(1,cb));
}

static void small_tank(std::shared_ptr<physika::gpu::Device> device) {
  auto in=scene();
  Record water;
  water.kind="liquid";
  water.parameters["voxel"]=.05f;
  water.profile={{"density",1000},{"viscosity",1.e-6f}};
  water.liquidBounds=std::array<Vec3,2>{{{0,0,0},{.1f,.1f,.1f}}};
  water.liquidBoxes.push_back({{.05f,.05f,.05f},{.1f,.1f,.1f},{},"GEOMETRY"});
  liquid_schema(in);
  physika::gpu::Limits card{};
  card.budget=2ull<<30;
  card.binding_bytes=128ull<<20;
  card.bindings=32;
  WorldInfo info{1,1,2ull<<30,card.budget,0,&card,device};
  auto module=physika::liquid::create(water,"liquid.0",{});
  in.keyed_substeps=129;
  auto plan=module->declare(in,info);
  require(plan.demand.poses.knots>=129*in.initial.at("pieces").count());
  require(plan.demand.device<card.budget && plan.demand.host<info.host_budget);
  // On a unified device the upload and readback both count towards
  // the device budget. Check full, independently padded allocations.
  auto contactCost=[&](uint32_t steps) {
    using physika::gpu::Memory;
    auto bodies=in.initial.at("pieces").count();
    auto times=sizeof(TimedImpulse)*steps;
    auto directory=16+32*bodies+times;
    auto page=sizeof(PressureLoad)*bodies+directory+40ull*physika::liquid::markerBlock;
    auto cost=device->cost({page,Memory::device});
    auto upload=device->cost({directory,Memory::upload});
    auto readback=device->cost({times,Memory::readback});
    cost.device+=upload.device+readback.device;
    cost.host+=directory+upload.host+readback.host;
    return cost;
  };
  in.keyed_substeps=513;
  auto before=contactCost(129),after=contactCost(513);
  auto longer=module->declare(in,info);
  require(longer.demand.device==plan.demand.device+after.device-before.device);
  require(longer.demand.host==plan.demand.host+after.host-before.host);
  info.device_budget=longer.demand.device-1;
  refuses("liquid.capacity",[&]{module->declare(in,info);});
  info.device_budget=card.budget;
  in.keyed_substeps=129;
  // A fracture adds receivers without changing the authored pieces.
  // No extra device scratch remains for the new reaction directory.
  {
    auto group=std::make_shared<physika::smoke::Feedback>();
    group->substeps=in.substeps;
    group->mobility=[](Id) -> physika::rigid::Mobility {
      throw std::runtime_error("Started the contact sweep without funding the shard buffers");
    };
    auto wet=physika::liquid::create(water,"liquid.0",group);
    wet->declare(in,info);
    auto shape=in.assets.insert(encode_shape({"BOX",2,{1,1,1}}));
    std::vector<Solid> shards;
    for(Id i=1;i<=512;++i) shards.push_back({i,shape,{1,1,1},0});
    auto walls=colliders(in.assets,shards,{1,16,1024,1024,128},device->limits());
    physika::gpu::Views views;
    physika::gpu::Chunks chunks;
    DeviceContext gpu{{views,views,chunks,{}},nullptr,walls.get(),nullptr};
    Generation prev{},next{};
    auto &fill=prev.tables.try_emplace("liquid.0",in.schemas.at("liquid.0")).first->second;
    fill.reserve(1);
    fill.resize(1);
    auto &pieces=prev.tables.try_emplace("pieces",in.initial.at("pieces").schema()).first->second;
    pieces.reserve(in.initial.at("pieces").count());
    pieces.resize(in.initial.at("pieces").count());
    prev.tables.try_emplace("links",in.initial.at("links").schema());
    next.tables.try_emplace("pieces",in.initial.at("pieces").schema());
    Ledger ledger;
    Tables inputs;
    HostField host;
    Read read;
    Context ctx{in,info,ledger,&prev,next,inputs,host,read,1ull<<30,{},{},1,&gpu};
    refuses("liquid.capacity",[&]{wet->step(ctx,in.clock.at(1));});
    // Fund the additional host intervals exactly. The contact upload
    // and readbacks still need their own space on the host.
    info.device_scratch=1ull<<30;
    ctx.remaining=(shards.size()-pieces.count())*(2*sizeof(physika::smoke::WaterHit)+
        sizeof(size_t)+(127+in.substeps)*sizeof(physika::smoke::WaterLoad));
    refuses("world.memory",[&]{wet->step(ctx,in.clock.at(1));});
    info.device_scratch=0;
    require(chunks.empty());
  }
  // A 512-cubed tank surrounding the same wet box must cost no
  // extra pressure storage, even at the minimum binding range.
  water.liquidBounds=std::array<Vec3,2>{{{0,0,0},{25.6f,25.6f,25.6f}}};
  auto sparse=physika::liquid::create(water,"liquid.0",{})->declare(in,info);
  require(sparse.demand.device==plan.demand.device && sparse.demand.host==plan.demand.host);
  // The same eight tiles meet at the origin even for a single
  // untanked voxel. A second, distant voxel needs its own halo.
  auto &box=water.liquidBoxes.front();
  box.center={};
  box.size={.05f,.05f,.05f};
  auto bounded=physika::liquid::create(water,"liquid.0",{})->declare(in,info);
  water.liquidBounds.reset();
  // At the origin, both feeds have one seed and eight tiles. Only
  // a prescribed velocity stages the port and the pressure mask.
  {
    using physika::gpu::Memory;
    auto feed=water;
    auto &b=feed.liquidBoxes.front();
    b.size={.025f,.025f,.025f};
    b.behavior="RESERVOIR";
    auto reservoir=physika::liquid::create(feed,"liquid.0",{})->declare(in,info).demand;
    b.behavior="REFILL";
    b.velocity={0,0,1};
    auto jet=physika::liquid::create(feed,"liquid.0",{})->declare(in,info).demand;
    auto mask=device->cost({8*512*4,Memory::readback});
    auto upload=device->cost({8,Memory::upload});
    require(jet.host==reservoir.host+sizeof(physika::liquid::Joint::Port)+mask.host+upload.host);
    require(jet.device==reservoir.device+mask.device+upload.device);
  }
  auto free_plan=physika::liquid::create(water,"liquid.0",{})->declare(in,info);
  require(free_plan.demand.device>=bounded.demand.device);
  auto far=box;
  far.center={4,0,0};
  water.liquidBoxes.push_back(far);
  require(physika::liquid::create(water,"liquid.0",{})->declare(in,info).demand.device>free_plan.demand.device);
  info.device_budget=1;
  refuses("liquid.capacity",[&]{module->declare(in,info);});
}

static void paddle() {
  using namespace physika;
  RigidSetup setup{};
  uint32_t rows[]={0,1};
  float zeros[6]{};
  setup.rows=rows;
  setup.v=setup.w=zeros;
  setup.settings.substeps=2;
  setup.settings.f1=1;
  setup.settings.dt=1.f/24;
  setup.settings.iterations=10;
  setup.settings.time_scale=1;
  for(int i=0;i<2;++i) {
    PieceSetup p{};
    p.id=i+1;
    p.mass=1;
    p.kinematic=1;
    p.mask=1;
    p.samples=std::make_unique<PieceSetup::Track>();
    p.samples->animated={1,1};
    p.xf={{float(i),0,0},{0,0,0,1},{1,1,1}};
    p.samples->track[0]=p.xf;
    float q=std::sqrt(.5f);
    p.samples->track[1]={{0,float(i),0},{0,0,q,q},{1,1,1}};
    if(i) {
      p.parent=0;
      for(auto &pose:p.samples->relative) pose=p.xf;
    }
    p.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.05f,.05f,.05f}});
    setup.bodies.push_back(std::move(p));
  }
  rigid::Solver solver(std::move(setup),1);
  solver.begin_frame(0);
  auto mid=solver.predict(1,.5f);
  solver.prepare_water(0);
  solver.step(0,0,{},0);
  auto actual=solver.motion(1,-1);
  for(int i=0;i<2;++i) {
    require(std::abs(actual.pose[i]-std::sqrt(.5f))<1.e-5f);
    require(std::abs(mid.pose[i]-actual.pose[i])<1.e-5f);
  }
}


static void rebound(bool drop) {
  using namespace physika;
  RigidSetup setup{};
  uint32_t rows[]={0,1};
  float v[6]={0,0,drop ? 0.f:-5.f},w[6]{};
  setup.rows=rows;
  setup.v=v;
  setup.w=w;
  setup.settings.substeps=10;
  setup.settings.f1=1;
  setup.settings.dt=drop ? .01f:.004f;
  if(drop) setup.settings.gravity[2]=-9.81f;
  setup.settings.iterations=10;
  setup.settings.time_scale=1;
  for(int i=0;i<2;++i) {
    PieceSetup p{};
    p.id=i+1;
    p.active=i==0;
    p.mass=p.mask=1;
    p.restitution=1;
    p.xf={{0,0,i ? -.05f:(drop ? .0623f:.14f)},{0,0,0,1},{1,1,1}};
    p.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.05f,.05f,.05f}});
    setup.bodies.push_back(std::move(p));
  }
  rigid::Solver solver(std::move(setup),1);
  solver.begin_frame(0);
  int boundaries=rigid::waterSteps(solver,2,false,drop ? .1f:.05f);
  require(boundaries>1 && 10%boundaries==0);
  // Two equal slices average 27 mm of travel. The last one covers
  // 39 mm under gravity, beyond a quarter of a 120 mm cell.
  if(drop) require(rigid::waterSteps(solver,2,false,.12f)==5);
  // A low-speed release can be below the restitution threshold.
  // Check the upward impulse during the tick and the fast rebound.
  float before=v[2],kick=0;
  for(int j=0;j<10;++j) {
    solver.step(0,j,{},0);
    auto after=solver.motion(0,-1).v[2];
    kick=std::max(kick,after-before);
    before=after;
  }
  require(kick>.2f);
  require(drop ? solver.motion(0,-1).pose[2]>.048f : before>0);
}

int main() {
  rebound(false);
  rebound(true);
  paddle();
  wet_fracture();
  attachment(false);
  attachment(true);
  attachment(false,true);
  blast();
  using physika::dust::emission_step;
  require(emission_step(.95f,false,4)==3);
  require(emission_step(1.f,false,4)==3);
  require(emission_step(.24f,false,4)==0);
  for (int n:{1,3,10,37}) for (int k=1;k<n;++k) {
    float knot=float(k)/n;
    require(emission_step(knot,false,n)==k);
    require(emission_step(knot,true,n)==k-1);
    float hit=physika::dust::impact_time(float(k-1)/n,knot,std::nextafter(1.f,0.f));
    require(emission_step(hit,false,n)==k-1);
    require(emission_step(std::nextafter(knot,0.f),false,n)==k-1);
  }
  auto masonry = physika::dust::powder(0);
  require(masonry.mass(0,0)==0);
  require(masonry.mass(2,0)==2*masonry.mass(1,0));
  require(masonry.mass(0,2000)==2*masonry.mass(0,1000));
  require(masonry.mass(1,1000)==masonry.mass(1,0)+masonry.mass(0,1000));
  for (auto id : {1,2}) {
    auto light = physika::dust::powder(id);
    require(light.mass(1,0)*10 < masonry.mass(1,0));
    require(light.mass(0,1000)*10 < masonry.mass(0,1000));
  }
  retries();
  twins(false);
  twins(true);
  graph();
  admission();
  joint_inputs();
  held_seam(false);
  held_seam(true);
  held_seam(true, true);
  held_seam(true, false, true);
  require(effects(false) == effects(true));
  effects(false,true);
  try {
    std::shared_ptr<physika::gpu::Device> device=physika::gpu::open();
    gap_entry(*device);
    small_tank(device);
    for(auto test:{Squeeze::boxes,Squeeze::wall,Squeeze::drum,Squeeze::filled})
      squeeze(device,test);
    pressure_cases(*device);
  } catch(const physika::core::Error &e) {
    if(e.code!="gpu.absent") throw;
    return 77;
  }
  std::cout << "PASS world\n";
}
