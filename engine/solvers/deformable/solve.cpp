// SPDX-License-Identifier: MIT OR Apache-2.0
#include "cloth_balls.h"
#include "cloth_links.h"
#include "cloth_predict.h"
#include "cloth_pressure.h"
#include "cloth_project.h"
#include "cloth_response.h"
#include "cloth_rods.h"
#include "cloth_solid.h"
#include "cloth_unpaired.h"
#include "cloth_update.h"
#include "cloth_walk.h"
#include "solve.h"
#include "prepare.h"
#include "plastic.h"
#include "solid_plastic.h"
#include "untangle.h"
#include "solvers/rigid/solver.h"
#include "world/colliders.h"
#include "core/vsim/json.h"
#include "world/module.h"
#include "world/storage.h"
#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <set>
std::shared_ptr<physika::gpu::Device>
deformable_cpu(uint32_t threads,
               const std::vector<physika::core::Vec3> &clearancePose,
               const std::function<void(const float *, uint32_t)> &poll);

namespace physika::deformable {
namespace {
using namespace physika;
using namespace core;
using namespace world;
using namespace gpu;
const Kernel &kernel(U op, bool unpaired = false) {
  static const Kernel links{"cloth_links", embedded::cloth_links, {64, 1, 1}, 31},
      rods{"cloth_rods", embedded::cloth_rods, {64, 1, 1}, 31},
      solid{"cloth_solid", embedded::cloth_solid, {64, 1, 1}, 31},
      pressure{"cloth_pressure", embedded::cloth_pressure, {64, 1, 1}, 31},
      balls{"cloth_balls", embedded::cloth_balls, {64, 1, 1}, 31},
      predict{"cloth_predict", embedded::cloth_predict, {64, 1, 1}, 31},
      update{"cloth_update", embedded::cloth_update, {64, 1, 1}, 31},
      response{"cloth_response", embedded::cloth_response, {64, 1, 1}, 31},
      single{"cloth_unpaired", embedded::cloth_unpaired, {64, 1, 1}, 31},
      walk{"cloth_walk", embedded::cloth_walk, {64, 1, 1}, 31},
      project{"cloth_project", embedded::cloth_project, {64, 1, 1}, 31};
  switch (op) {
    case 0: case 17: return predict;
    case 1: case 3: case 4: case 9: case 12: case 13: case 24: case 57: case 58: case 59:
    case 60: case 61: case 62: case 63: case 64: return update;
    case 2: return project;
    case 5: case 7: case 8: case 11: return unpaired ? single : response;
    case 10: case 56: return walk;
    case 14: case 15: case 16: return pressure;
    case 18: case 19: case 50: return balls;
    case 20: case 21: case 22: case 23: return solid;
    case 30: case 31: case 32: case 33: case 34: case 35: return rods;
    case 40: case 41: case 42: case 43: case 44: case 45: return links;
    default: throw std::logic_error("Unknown deformable pass");
  }
}

std::vector<Kernel> sheetKernels(bool contacts, bool unpaired) {
  std::vector<Kernel> kernels{kernel(0), kernel(1), kernel(2)};
  if (contacts) {
    kernels.push_back(kernel(5, unpaired));
    kernels.push_back(kernel(10));
  }
  return kernels;
}

// Host and GPU arithmetic need not agree. Share one decision
// across Blender processes for the entire capture, independent of the
// requested tick or worker count. A checkpoint carries its own decision.
namespace fs = std::filesystem;
fs::path choicePath(Hash key) {
  fs::path root;
#ifdef _WIN32
  if (auto local = _wgetenv(L"LOCALAPPDATA")) root = local;
#else
  if (auto xdg = std::getenv("XDG_DATA_HOME")) root = xdg;
  if (root.empty())
    if (auto home = std::getenv("HOME")) root = fs::path(home) / ".local/share";
#endif
  return root.is_absolute() ? root / "physika" / "cloth" / hex(key) : fs::path{};
}

enum class Choice { unknown, host, device };
Choice readChoice(const fs::path &path) {
  if (!path.empty()) {
    auto c = std::ifstream(path, std::ios::binary).get();
    if (c == 'C') return Choice::host;
    if (c == 'G') return Choice::device;
  }
  return Choice::unknown;
}

Choice publishChoice(const fs::path &path, bool host) {
  if (path.empty()) return Choice::unknown;
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  if (ec) return Choice::unknown;
  auto tmp = path;
  tmp += "." + std::to_string(std::random_device{}()) + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  if (!out) return Choice::unknown;
  out.put(host ? 'C' : 'G');
  out.close();
  // A hard link publishes a complete record without replacing a concurrent
  // winner. Do not use a time-dependent choice on read-only installations.
  if (out) fs::create_hard_link(tmp, path, ec);
  fs::remove(tmp, ec);
  return readChoice(path);
}

void check(bool ok, int line) {
  if (!ok)
    throw std::runtime_error("cloth input or capacity error at line " +
                             std::to_string(line));
}
#define CHECK(x) check(bool(x), __LINE__)
constexpr Vec3 one{1, 1, 1};

// Keep each material corner at a stable address. A split can only partition
// the rows of an existing fan. Descendants of distinct colour endpoints
// therefore never alias, even when several tips advance in one tick.
using Range = std::array<U, 2>;
struct Fracture {
  struct Row {
    Edge bind;
    U index, spare = UINT32_MAX;
    // a,b on first and second triangles for springs, a,b,c,d plus
    // the second copy of c,d for hinges.
    std::array<U, 6> corner{};
    bool interior = false;
  };
  U active = 0;
  std::vector<Row> rows;
  std::vector<std::vector<U>> touching;
  std::vector<float> area;
  std::vector<Range> ranges;
  std::map<const void *, char *> upload;

  template <class T> void patch(std::vector<T> &v, U first, U count = 1) {
    if (count)
      std::memcpy(upload.at(v.data()) + sizeof(T) * first, v.data() + first, sizeof(T) * count);
  }

  void prepare(Model &model, bool growing) {
    auto &p = model.points;
    auto &s = model.surface;
    auto &faces = s.triangles;
    active = p.nodes.size();
    U n = growing ? U(faces.size()) : active;
    CHECK(active <= n);
    ranges.resize(2 * n);
    for (U k = 0; k < 2; ++k)
      for (U i = 0; i < active; ++i) {
        U j = k * (active + 1) + i;
        ranges[k * n + i] = {s.offsets.at(j), s.offsets.at(j + 1)};
      }
    if (!growing)
      return;
    p.nodes.resize(n);
    p.position.resize(n);
    p.velocity.resize(n);
    p.owner.resize(n);
    p.spacing.resize(n, 1e30f);
    p.pin.resize(n);
    p.inverseMass.resize(n);
    s.closed.resize(n, UINT32_MAX);
    // Long-range pin projections and yarns would span the cut.
    for (auto &node : p.nodes) {
      CHECK(!node.partners && !node.targeted() && !node.chamber);
      node.anchor = -1;
    }
    using Pair = std::pair<U, U>;
    std::map<Pair, std::vector<U>> sides;
    for (U t = 0; t < faces.size(); t += 3) {
      auto a = sub(p.position[faces[t + 1]], p.position[faces[t]]);
      auto b = sub(p.position[faces[t + 2]], p.position[faces[t]]);
      area.push_back(.5f * length({a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                   a[0] * b[1] - a[1] * b[0]}));
      CHECK(area.back() > 0);
      for (U k = 0; k < 3; ++k)
        sides[std::minmax(faces[t + k], faces[t + (k + 1) % 3])].push_back(t);
    }
    auto corner = [&](U t, U v) {
      for (U k = t; k < t + 3; ++k)
        if (faces[k] == v)
          return k;
      throw std::runtime_error("Missing fracture corner");
    };
    touching.resize(n);
    auto original = std::move(model.distances);
    auto &schedule = model.distances;
    schedule = {};
    std::vector<U> spare;
    U at = 0;
    for (U count : original.counts) {
      U first = schedule.edges.size(), extra = 0;
      for (U j = 0; j < count; ++j) {
        auto e = original.edges[at++];
        if (e.mode)
          continue;
        Row r{e, U(schedule.edges.size())};
        bool hinge = e.c != UINT32_MAX;
        auto &pair = sides.at(hinge ? Pair(std::minmax(e.c, e.d)) : Pair(std::minmax(e.a, e.b)));
        CHECK(pair.size() == 1 || pair.size() == 2);
        U t = pair.front(), u = pair.back();
        r.interior = t != u;
        if (hinge) {
          CHECK(r.interior);
          if (faces[t] != e.a && faces[t + 1] != e.a && faces[t + 2] != e.a)
            std::swap(t, u);
          r.corner = {corner(t, e.a), corner(u, e.b), corner(t, e.c),
                      corner(t, e.d), corner(u, e.c), corner(u, e.d)};
        } else {
          r.corner = {corner(t, e.a), corner(t, e.b), corner(u, e.a), corner(u, e.b)};
          if (r.interior) {
            spare.push_back(rows.size());
            ++extra;
          }
        }
        for (U k = 0; k < (hinge ? 6u : 4u); ++k)
          touching[r.corner[k]].push_back(rows.size());
        rows.push_back(r);
        schedule.edges.push_back(e);
      }
      if (first != schedule.edges.size())
        schedule.counts.push_back(schedule.edges.size() - first);
      if (extra) {
        schedule.counts.push_back(extra);
        for (U j : spare) {
          rows[j].spare = schedule.edges.size();
          schedule.edges.push_back(Edge{UINT32_MAX});
        }
        spare.clear();
      }
    }
    if (model.quality && !rows.empty()) {
      // The free cage uses one uniform spring law.
      for (auto &row : rows) stiffness = std::max(stiffness, 1 / row.bind.compliance);
      CHECK(stiffness > 0);
    }
    // Reserve two diffusion entries per corner, even on a boundary.
    CHECK(s.incident.size() >= n && s.offsets.at(active) == n);
    auto old = std::move(s.incident);
    s.incident.reserve(3 * n);
    s.incident.assign(old.begin(), old.begin() + n);
    for (U i = 0; i < active; ++i) {
      auto &r = ranges[n + i];
      U start = s.incident.size();
      if (!model.quality)
        for (U k = r[0]; k < r[1]; ++k)
          s.incident.push_back(old[k]);
      r = {start, U(s.incident.size())};
      s.incident.resize(start + 2 * (ranges[i][1] - ranges[i][0]));
    }
  }

  void advance(Model &model, float *world, float *local, float *velocity,
               std::vector<float> &held) {
    auto &p = model.points;
    auto &s = model.surface;
    auto &faces = s.triangles;
    U n = faces.size();
    std::cout.write(reinterpret_cast<const char *>(world), 12ull * active);
    CHECK(std::cout.flush());
    U count;
    CHECK(std::cin >> count && count <= n - active);
    std::set<U> dirty, fans;
    while (count--) {
      U a, size;
      CHECK(std::cin >> a >> size && a < active && !p.pin[a]);
      U b = active++;
      auto &r = ranges[a];
      CHECK(size && size < r[1] - r[0]);
      std::set<U> moved;
      for (U j = 0; j < size; ++j) {
        U t;
        CHECK(std::cin >> t && t < n / 3);
        moved.insert(t);
      }
      auto end = std::stable_partition(s.incident.begin() + r[0], s.incident.begin() + r[1],
                                       [&](U t) { return !moved.count(t); });
      U mid = end - s.incident.begin();
      CHECK(r[1] - mid == size);
      ranges[b] = {mid, r[1]};
      r[1] = mid;
      ranges[n + b][0] = ranges[n + a][0] + 2 * (mid - r[0]);
      for (U t : moved)
        for (U k = 3 * t; k < 3 * t + 3; ++k) {
          if (faces[k] == a) {
            faces[k] = b;
            patch(faces, k);
            dirty.insert(touching[k].begin(), touching[k].end());
          }
          fans.insert(faces[k]);
        }
      fans.insert(a);
      patch(ranges, a);
      patch(ranges, b);
      patch(s.incident, r[0], ranges[b][1] - r[0]);
      p.nodes[b] = p.nodes[a];
      for (auto data : {world, local, velocity})
        std::copy_n(data + 3 * a, 3, data + 3 * b);
      for (U k : {a, b}) {
        std::fill_n(held.data() + 4 * k, 4, 0);
        std::fill_n(held.data() + 4 * (n + k), 4, 0);
      }
    }
    for (U i : fans) {
      auto &node = p.nodes[i];
      auto &neighbors = ranges[n + i];
      neighbors[1] = neighbors[0];
      float sum = 0;
      std::set<U> adjacent;
      node.h2 = p.spacing[i] = 1e30f;
      for (U j = ranges[i][0]; j < ranges[i][1]; ++j) {
        U t = s.incident[j];
        sum += area[t];
        for (U k = 3 * t; k < 3 * t + 3; ++k) {
          U u = faces[k];
          if (i == u)
            continue;
          float d = length(sub(node.rest, p.nodes[u].rest));
          p.spacing[i] = std::min(p.spacing[i], d);
          if (model.quality) {
            adjacent.insert(u);
            continue;
          }
          if (p.pin[i] || p.pin[u])
            continue;
          node.h2 = std::min(node.h2, d * d);
          s.incident[neighbors[1]++] = u;
        }
      }
      if (!p.pin[i]) {
        float mass = sum * density / 3;
        if (!(mass > 0 && std::isfinite(mass) && std::isfinite(1 / mass)))
          throw core::Error("softbody.mass", "Invalid split point mass.",
                            "Give each split point positive area and finite density.");
        if (model.quality) {
          // Bound the highest local spring frequency after redistribution.
          auto required =
              std::ceil(4 * std::sqrt(2 * stiffness * adjacent.size() / mass) / model.fps);
          model.baseSteps = model.contactSteps = std::max(model.baseSteps, admitSteps(required, model.maxSteps));
        }
        p.inverseMass[i] = 1 / mass;
        patch(p.inverseMass, i);
      }
      patch(p.nodes, i);
      patch(ranges, n + i);
      patch(s.incident, neighbors[0], neighbors[1] - neighbors[0]);
    }
    auto &edges = model.distances.edges;
    for (U id : dirty) {
      auto &row = rows[id];
      auto &c = row.corner;
      auto &e = edges[row.index];
      e = row.bind;
      e.a = faces[c[0]];
      e.b = faces[c[1]];
      if (e.c != UINT32_MAX) {
        e.c = faces[c[2]];
        e.d = faces[c[3]];
        if (e.c != faces[c[4]] || e.d != faces[c[5]])
          e.a = UINT32_MAX;
      } else if (row.interior && (e.a != faces[c[2]] || e.b != faces[c[3]])) {
        auto &other = edges[row.spare];
        other = e;
        other.a = faces[c[2]];
        other.b = faces[c[3]];
        float a = area[c[0] / 3], b = area[c[2] / 3];
        auto divide = [](Edge &lip, float share) {
          if (lip.compliance > 0) lip.compliance /= share;
          if (lip.compression > 0) lip.compression /= share;
          lip.tensionDamping *= share;
          lip.compressionDamping *= share;
        };
        divide(e, a / (a + b));
        divide(other, b / (a + b));
        patch(edges, row.spare);
      }
      patch(edges, row.index);
    }
  }
  float density = 0, stiffness = 0;
};

struct Batch {
  Device &device;
  Assets assets;
  std::vector<std::unique_ptr<Buffer>> storage;
  std::unique_ptr<Colliders> service;
  std::unique_ptr<world::Storage> arena;
  Views views;
  Chunks commands;
  uint64_t staged = 0;
  // Parameters and collider uploads live until the recording is drained.
  // Pose and mesh columns outlive individual submissions and stay separate.
  std::unique_ptr<Buffer> staging;
  size_t cursor = 0;
  Page stage(const void *src, size_t bytes) {
    const size_t align = std::max<uint64_t>(device.limits().alignment, 4);
    cursor = (cursor + align - 1) / align * align;
    auto &b = *staging;
    CHECK(bytes <= b.view().bytes);
    if (cursor + bytes > b.view().bytes)
      run();
    auto p = b.view();
    p.offset += cursor;
    p.bytes = bytes;
    std::memcpy(static_cast<char *>(b.mapped()) + cursor, src, bytes);
    cursor += bytes;
    return p;
  }
  Step step{views, views, commands, [this](const View &v, ByteView src) {
              auto dst = v.pages.at(0);
              CHECK(dst.bytes >= src.size);
              dst.bytes = src.size;
              auto input = stage(src.data, src.size);
              staged += src.size;
              commands.push_back({"upload",
                                  uint32_t(src.size),
                                  {Copy{input, dst}, Barrier{}}});
            }};
  void (*progress)(U);
  Batch(Device &d, void (*notify)(U)) : device(d), progress(notify) {}
  View buffer(const void *data, size_t n, uint32_t stride) {
    auto &b = storage.emplace_back(
        device.allocate({n * stride, data ? Memory::upload : Memory::device}));
    if (data)
      std::memcpy(b->mapped(), data, n * stride);
    return {{b->view()}, n, stride, uint32_t(n)};
  }
  template <class T> View col(const std::vector<T> &data) {
    return buffer(data.data(), data.size(), sizeof(T));
  }
  template <class T> T *read(Page p) {
    auto &b =
        storage.emplace_back(device.allocate({p.bytes, Memory::readback}));
    commands.push_back(
        {"read", uint32_t(p.bytes), {Copy{p, b->view()}, Barrier{}}});
    return static_cast<T *>(b->mapped());
  }
  void run() {
    // A dense contact batch can span thousands of submissions. Report
    // on the submitting thread so a blocked driver still goes silent.
    auto receipt = device.executor().run(commands, device.completed(), 0, [this](gpu::Progress) {
      if (progress) progress(UINT32_MAX);
      return true;
    });
    device.wait(receipt.signal);
    device.executor().collect();
    if (progress) progress(UINT32_MAX);
    commands.clear();
    cursor = 0;
  }
  void init() {
    device.warm(Colliders::kernel());
    arena = std::make_unique<world::Storage>(device, service->plan(), 0);
    views = arena->views(0, 0);
    Views encoded;
    for (auto &[hash, bytes] : assets.all())
      encoded[hex(hash)] = buffer(bytes.data(), bytes.size(), 1);
    service->bake(step, encoded);
    CHECK(staged <= service->uploads(0).bake);
    staged = 0;
  }
  Poses pose(std::vector<Id> ids, std::vector<Vec3> p,
             const std::vector<Quat> &orient) {
    Poses result{};
    auto n = ids.size();
    result.pieces = {uint32_t(n),
                     {{"id", col(ids)},
                      {"P", col(p)},
                      {"orient", col(orient)},
                      {"scale", col(std::vector<Vec3>(n, one))},
                      {"jump", col(std::vector<uint32_t>(n))}}};
    return result;
  }
};

// A structural row can restore its own length only to have its neighbors
// squeeze it again in the same sweep. Use the final positions already
// read back for publication, before committing any history.
struct Compression {
  struct Row {
    U a, b;
    float rest, share, alpha, duration;
  };
  std::vector<Row> rows;
  std::vector<unsigned char> incident;
  U next = 0;

  void prepare(const Model &model, const U *shape) {
    const auto &edges = model.distances.edges;
    const auto &points = model.points;
    const auto &w = points.inverseMass;
    const float rate = model.fps * model.baseSteps;
    for (const auto &e : edges) {
      // Compare both ends of a tick against the same structural metric.
      if (e.c != UINT32_MAX || !(e.limit > 0) ||
          (shape && shape[e.a] && shape[e.b])) continue;
      const auto &fabric = model.surface.materials[points.owner[e.a]];
      float mobility = w[e.a] + w[e.b];
      if (!(mobility > 0 && fabric.selfGap > 0)) continue;
      // Estimate the larger endpoint's share of a fresh XPBD correction,
      // in units of clearance. Use a short probe to discount compliant
      // yarns. The response time dt/sqrt(12) only controls the clock.
      float share = std::max(w[e.a], w[e.b]) / mobility / std::max(fabric.shell, fabric.selfGap);
      float alpha = 12 * e.compliance / mobility;
      // Even total collapse at the coarsest clock cannot slow the decay.
      if (e.rest * share > .4f * (1 + alpha * rate * rate))
        rows.push_back({e.a, e.b, e.rest, share, alpha, e.duration});
    }
    if (!rows.empty()) incident.resize(w.size());
  }

  U forecast(const float *before, const float *after, float start, float dt, U steps, U ceiling, bool onset) {
    std::fill(incident.begin(), incident.end(), 0);
    U shared = 0;
    float peak = 0;
    for (const auto &r : rows) {
      if (start < r.duration) continue; // Rest length still changing.
      auto span = [&](const float *p) {
        Vec3 d;
        for (U k = 0; k < 3; ++k) d[k] = p[3*r.a+k] - p[3*r.b+k];
        return length(d);
      };
      // Only charge the compression that persisted through the sweep.
      float squeeze = r.rest - std::max(span(before), span(after));
      float load = squeeze * r.share / (1 + r.alpha / (dt * dt));
      peak = std::max(peak, load);
      if (onset && load > .5f && shared < 2) {
        for (U i : {r.a, r.b})
          if (incident[i] < 2 && ++incident[i] == 2) ++shared;
      }
    }
    // A tight fold at a single vertex does not justify changing the
    // whole sheet's clock. Look for persistent compression spreading
    // across multiple junctions before starting a refinement.
    if (onset && shared < 2) return 0;
    // Reserve half the clearance for the opposing surface. Bound changes
    // in both directions, releasing the extra resolution half as fast.
    float change = std::clamp(peak - .5f, -.08f, .16f);
    U aim = U(std::round(steps * (1 + change)));
    // On coarse clocks the entire decay can round to zero.
    if (change == -.08f && aim == steps) --aim;
    return std::min(ceiling, aim);
  }
};

struct Params {
  U pass, start, count, leaves;
  float dt, shell, begin, frac;
  U wallCount;
  U vertices, solids;
  U roundIndex, rounds, nodeLimit, fields;
  U stride, first;
  float elapsed;
  U laneWidth;
  Vec3 origin;
  float slack = 0;
  U batchSize, rowBase, pairLimit, crossingBase, sheets;
};
// World owns the local state and publishes world positions. The authored
// poses are immutable under the checkpoint key.
struct Deformable final : Module {
  U n, links, freeCount;
  Demand demand;
  std::function<void(Context &)> sample;
  std::function<void(Checkpoint &)> motion;
  Declaration declare(const Intent &, const WorldInfo &) const override {
    Declaration d;
    d.demand = demand;
    d.resumable = true;
    d.where = Residency::gpu;
    d.owns = {
        {"cloth",
         {{"P", Type::f32, 3, PUBLISHED, "m"},
          {"v", Type::f32, 3, BOTH, "m/s"},
          {"local", Type::f32, 3, STATE, "m"}},
         n}};
    if (links)
      d.owns.push_back({"constraints", {{"cause", Type::u32, 1, PUBLISHED, ""},
          {"tick", Type::i64, 1, PUBLISHED, "tick"}, {"fraction", Type::f32, 1, PUBLISHED, ""},
          {"load", Type::f32, 1, PUBLISHED, "N"}, {"strain", Type::f32, 1, PUBLISHED, ""},
          {"substep", Type::u32, 1, PUBLISHED, ""}, {"steps", Type::u32, 1, PUBLISHED, ""}}, links});
    if (freeCount)
      d.owns.push_back({"anchors", {{"P", Type::f32, 3, BOTH, "m"},
          {"orient", Type::f32, 4, BOTH, ""}, {"v", Type::f32, 3, BOTH, "m/s"},
          {"w", Type::f32, 3, BOTH, "rad/s"}}, freeCount});
    return d;
  }
  void init(Context &ctx) override { sample(ctx); }
  StepResult step(Context &ctx, const Tick &) override {
    sample(ctx);
    return {};
  }
  void checkpoint(Checkpoint &io, Context *) override { motion(io); }
};

// Each attempt rebuilds the contact graph from the same committed pose
// and velocities, including on resume.
std::unique_ptr<rigid::Solver> freeWorld(const Model &model, const Table &last, U steps, float dt) {
  RigidSetup scene{};
  auto &settings = scene.settings;
  settings.substeps = steps;
  settings.f1 = 1;
  settings.dt = dt;
  settings.time_scale = 1;
  // Converge coupled translation and rotation before measuring a blocked
  // link's reaction, even when the supported door is lighter than the cloth.
  settings.iterations = 32;
  std::copy_n(model.gravity.data(), 3, settings.gravity);
  std::vector<U> rows(model.freeBodies.size());
  std::iota(rows.begin(), rows.end(), 0u);
  scene.rows = rows.data();
  scene.v = last.get<float>("v", 3);
  scene.w = last.get<float>("w", 3);
  for (U i : rows) {
    auto &spec = model.freeBodies[i];
    PieceSetup b{};
    b.id = i+1;
    b.active = spec.active;
    b.margin = spec.margin;
    b.mass = spec.mass;
    b.mask = 1;
    b.friction = spec.friction;
    b.restitution = spec.restitution;
    b.lin_damp = spec.linearDrag;
    b.ang_damp = spec.angularDrag;
    b.use_margin = 1;
    std::copy_n(last.get<float>("P", 3)+3*i, 3, b.xf.p);
    std::copy_n(last.get<float>("orient", 4)+4*i, 4, b.xf.q);
    std::fill_n(b.xf.s, 3, 1.f);
    world::load_collision(b, model.rigidShapes, spec.shape);
    scene.bodies.push_back(std::move(b));
  }
  scene.joints = model.joints;
  auto solver = std::make_unique<rigid::Solver>(std::move(scene), 1);
  solver->begin_frame(0);
  return solver;
}

void publishBodies(const Model &model, Table &out, rigid::Solver *trial) {
  out.resize(model.freeBodies.size());
  for (U i = 0; i < out.count(); ++i) {
    auto &b = model.freeBodies[i];
    auto m = trial ? trial->motion(i, 1) : rigid::Solver::Motion{};
    std::copy_n(trial ? m.pose.data() : b.position.data(), 3, out.get<float>("P",3)+3*i);
    std::copy_n(trial ? m.pose.data()+3 : b.rotation.data(), 4, out.get<float>("orient",4)+4*i);
    std::copy_n(trial ? m.v.data() : b.velocity.data(), 3, out.get<float>("v",3)+3*i);
    std::copy_n(trial ? m.w.data() : b.spin.data(), 3, out.get<float>("w",3)+3*i);
  }
  if (trial && !trial->stats().capped_velocity.ids.empty())
    throw Error("constraint.velocity", "Rigid attachment exceeds the speed limit.",
                "Reduce attachment travel or increase the rigid mass.");
}
} // namespace

Vec3 localize(std::vector<Vec3> &x, std::vector<Node> &nodes, const std::vector<U> &component) {
  // Choose the grid from the first connected patch's bounds.
  // Build the rest metric in the integration frame because
  // rounding edges in a different frame preloads an unstressed fabric.
  // Use a power-of-two cell enclosing the patch's span. Snapping the
  // centre removes the large common translation without introducing
  // low bits from an unrelated vertex into every subtraction.
  const U n = x.size();
  Vec3 origin{};
  double span = 0;
  for (U k = 0; k < 3; ++k) {
    float lo = x[0][k], hi = lo;
    for (U i = 1; i < n; ++i) {
      if (component[i] != component[0]) continue;
      lo = std::min(lo, x[i][k]);
      hi = std::max(hi, x[i][k]);
    }
    origin[k] = .5f * lo + .5f * hi;
    span = std::max(span, double(hi) - lo);
  }
  // An isolated point has zero span. Use a metre cell in that case.
  int exponent = 0;
  double fraction = std::frexp(span, &exponent);
  double cell = std::ldexp(1., exponent - (fraction == .5));
  for (U k = 0; k < 3; ++k) {
    float shift = float(std::round(origin[k] / cell) * cell);
    // A common origin must preserve every input coordinate on this
    // axis. A small patch near zero can otherwise collapse when the
    // first patch is far away. Zero always preserves the source bits.
    for (const auto &point : x)
      if (point[k] - shift + shift != point[k]) {
        shift = 0;
        break;
      }
    origin[k] = shift;
  }
  for (U i = 0; i < n; ++i) {
    nodes[i].rest = x[i];
    x[i] = sub(x[i], origin);
  }
  return origin;
}

// Interior links share the metric ramp and endpoint coloring, but never
// contribute to surface spacing, diffusion, attachment paths or contact.
void Distances::internal(U a, U b, float length, float scale, float tension,
                         float compression, float pullDrag, float pushDrag, bool prescribed) {
  if (!tension && !compression) return;
  auto compliance = [](float k) { return k > 0 ? 1.f / k : -1.f; };
  Edge e{a, b, length * scale, compliance(tension), length,
       std::sqrt(std::abs(1 - scale))};
  e.compression = compliance(compression);
  e.tensionDamping = tension ? pullDrag : 0;
  e.compressionDamping = compression ? pushDrag : 0;
  add(e, prescribed);
}

bool Coloring::Colors::contains(U color) const {
  return color < firstFree || std::binary_search(higher.begin(), higher.end(), color);
}

void Coloring::Colors::insert(U color) {
  if (color != firstFree) {
    higher.insert(std::lower_bound(higher.begin(), higher.end(), color), color);
    return;
  }
  ++firstFree;
  auto next = higher.begin();
  while (next != higher.end() && *next == firstFree) {
    ++firstFree;
    ++next;
  }
  higher.erase(higher.begin(), next);
}

U Coloring::reserve(const U *vertices, U count) {
  U g = 0;
  for (U k = 0; k < count; ++k)
    g = std::max(g, used[vertices[k]].firstFree);
  while (std::any_of(vertices, vertices + count, [&](U i) { return used[i].contains(g); }))
    ++g;
  for (U k = 0; k < count; ++k)
    used[vertices[k]].insert(g);
  return g;
}

void Distances::add(Edge edge, bool prescribed) {
  U vertices[] = {edge.a, edge.b, edge.c, edge.d};
  U count = edge.c == UINT32_MAX ? 2 : 4;
  U g = colors.reserve(vertices, count);
  if (g == groups.size())
    groups.emplace_back();
  // Reserve the color even if all endpoints are prescribed.
  if (!prescribed)
    groups[g].push_back(edge);
}

Distances::Schedule Distances::pack() && {
  Schedule result;
  for (auto &g : groups) {
    result.counts.push_back(g.size());
    result.edges.insert(result.edges.end(), g.begin(), g.end());
  }
  groups.clear();
  colors = Coloring(0);
  return result;
}

std::string solve(Model &model, Source &source, const std::filesystem::path &raw,
           Hash key, U target, U threads, const std::filesystem::path &folder,
           gpu::Session *session, int64_t &published) {
  Fracture fracture;
  fracture.prepare(model,source.growing);
  fracture.density = model.quality ? source.density : model.surface.materials[0].density;
  auto &x = model.points.position;
  auto &v = model.points.velocity;
  auto &w = model.points.inverseMass;
  auto &spacing = model.points.spacing;
  auto &pin = model.points.pin;
  auto &owner = model.points.owner;
  auto &nodes = model.points.nodes;
  auto &faces = model.surface.triangles;
  auto &offset = model.surface.offsets;
  auto &incident = model.surface.incident;
  auto &fabrics = model.surface.materials;
  auto &dynamicSheet = model.surface.dynamic;
  auto &edges = model.distances.edges;
  const U n = x.size(), m = faces.size() / 3, sheets = fabrics.size();
  const U frames = model.frames, bodies = model.bodies, quality = model.quality;
  // Open cloth sweeps use the shortest structural yarn for free travel.
  // In a skew quad the shear diagonal can be arbitrarily shorter. Counting
  // translation against that diagonal changes the elastic clock (and the
  // stiffness of a single projection sweep) even with no change of shape.
  std::vector<float> yarn(n, std::numeric_limits<float>::max());
  // A mixed take may contain open cloth and springs beside a solid.
  std::vector<bool> solidSheet(sheets);
  for (const auto &tet : model.tets) solidSheet[owner[tet.vertices[0]]] = true;
  std::vector<U> shortShear;
  if (quality && !source.growing) {
    // Only structural distance rows carry a crimp limit.
    for (const auto &e : edges)
      if (e.c == UINT32_MAX && e.limit > 0) {
        yarn[e.a] = std::min(yarn[e.a], e.initial);
        yarn[e.b] = std::min(yarn[e.b], e.initial);
      }
    for (U i = 0; i < n; ++i)
      if (yarn[i] == std::numeric_limits<float>::max()) yarn[i] = spacing[i];
    for (U j = 0; j < edges.size(); ++j) {
      const auto &e = edges[j];
      if (e.c != UINT32_MAX || e.mode || e.compression != -2 || e.rest <= 0 || e.initial <= 0 ||
          model.surface.closed[e.a] != UINT32_MAX) continue;
      if ((e.initial < yarn[e.a] && !pin[e.a]) ||
          (e.initial < yarn[e.b] && !pin[e.b]))
        shortShear.push_back(j);
    }
  }
  float unresolved = 0;
  for (const auto &fabric : fabrics) unresolved = std::max(unresolved, fabric.unresolvedSteps);
  const float fps = model.fps, minShell = model.minShell;
  Params p{};
  // Preserve the exact authored positions on frame zero and for hard
  // pins. The simulation and checkpoints only consume local coordinates.
  p.origin = model.fieldOrigin;
  Motion motion{{}, {}, std::vector<Vec3>(bodies), std::vector<Quat>(bodies)};
  motion.targets.reserve(n);
  for (U i = 0; i < n; ++i) {
    motion.targets.push_back(model.pose.empty() ? nodes[i].rest : model.pose[i]);
    nodes[i].rest = x[i];
    if (!model.pose.empty()) x[i] = sub(model.pose[i], model.origin);
  }
  p.sheets = sheets;
  p.fields = model.fields;
  p.shell = model.shell;
  // Rigid shapes and fields require device services. For pure strands,
  // select the native Slang executor on CPU-only hosts, avoiding a
  // software Vulkan dispatch for every tree level.
  const bool pureRods = sheets == 1 && model.strands.points.size() == n;
  const bool nativeRods = pureRods && !bodies && !p.fields;
  const bool hostFits = quality && !bodies && !p.fields && n <= hostVertexLimit && m <= 4096;
  // Without another surface or enabled self-contact, no pair can
  // contribute a correction. Keep the elastic steps and their exact dt.
  const bool contacts = bodies || sheets > 1 || fabrics.front().selfGap > 0;
  // pinch needs three distinct owners: the point and two prescribed
  // faces. Include every sheet and keep the full response for rigid bodies.
  const bool unpaired = sheets < 3 && !bodies;
  // A scripted collider is also a sheet, but cannot close a support loop.
  U mobileSheets = 0;
  bool selfContact = false;
  for (U i = 0; i < sheets; ++i) {
    if (!dynamicSheet[i]) continue;
    ++mobileSheets;
    selfContact |= fabrics[i].selfGap > 0;
  }
  const bool trackSupport = !pureRods && (selfContact || mobileSheets > 1);
  // Only dynamic bodies participate in the separate rigid skin sweep.
  const bool rigidContact = std::any_of(model.freeBodies.begin(), model.freeBodies.end(),
                                        [](const FreeBody &body) { return body.active; });

  const bool prescribedOnly = quality &&
      std::none_of(dynamicSheet.begin(), dynamicSheet.end(), [](bool d) { return d; });
  const bool pinnedSolid = prescribedOnly && !model.tets.empty();
  // Keep the bending block between yarn and membrane projections.
  U first = 0, end = 0;
  while (first < edges.size() && edges[first].c == UINT32_MAX)
    ++first;
  end = first;
  while (end < edges.size() && edges[end].c != UINT32_MAX)
    ++end;
  const U hingeCount = end - first;
  // Compare hinge rows and contact leaves for device selection.
  // Never time a live simulation:
  // replay and partial checkpoints must select the same arithmetic.
#ifdef __APPLE__
  // Metal stayed behind the host across this range. Avoid opening it.
  const bool compare = false;
#else
  const bool compare = hostFits && model.modifierSheet != UINT32_MAX &&
      model.tets.empty() && model.strands.points.empty() && model.links.empty() &&
      hingeCount && uint64_t(hingeCount) + (contacts ? m : 0) > 4400;
#endif
  auto index = folder / "checkpoint.json";
  std::string checkpoint;
  if (!folder.empty() && fs::exists(index)) {
    std::ifstream file(index);
    checkpoint.assign(std::istreambuf_iterator<char>(file), {});
    CHECK(!checkpoint.empty());
  }
  auto path = compare ? choicePath(key) : fs::path{};
  Choice choice = readChoice(path);
  if (compare && !checkpoint.empty())
    choice = vsim::Json(checkpoint).root()["cloth_host"].number(1) ? Choice::host : Choice::device;

  // A short capture can end before device creation. Give cached pipelines
  // time to finish, but let an eligible host solve while cold compilation
  // continues on the worker. A previously chosen device always waits.
  if (compare && choice == Choice::unknown && !path.empty() && session) {
    session->prepare([contacts, unpaired] {
      auto device = gpu::open();
      if (device->limits().vendor == 0x10de && !device->limits().software)
        device->warm_group(sheetKernels(contacts, unpaired));
      return device;
    });
    if (session->preparing.valid() &&
        session->preparing.wait_for(std::chrono::milliseconds(300)) == std::future_status::timeout)
      choice = publishChoice(path, true);
  }
  std::shared_ptr<Device> gpu;
  if (!hostFits || (compare && choice != Choice::host)) {
    try {
      gpu = gpu::acquire(session);
    } catch (const Error &error) {
      if (choice == Choice::device || (!compare && (!nativeRods || error.code != "gpu.absent"))) throw;
    }
  }
  bool small = hostFits && (!gpu || gpu->limits().vendor != 0x10de ||
      gpu->limits().software || gpu->limits().bindings < 31);
  if (compare) {
    if (choice == Choice::unknown) choice = publishChoice(path, small);
    if (choice == Choice::host) small = true;
    if (choice == Choice::device && small)
      throw Error("cloth.device", "The GPU used by this cloth bake is unavailable.",
                  "Restore the original device to reproduce this take.");
  }
  const bool host = small || !gpu || (nativeRods && gpu->limits().software);
  U workers = std::min(threads, std::max(1u, (contacts || pureRods) ? m / 32 : 0u));
  // Small sheets repeatedly cross barriers with just a few groups.
  // Keep a team of up to four, then add capacity with the face count.
  if (small && !pureRods) workers = std::min(workers, std::max(4u, m / 160));
  std::vector<U> elements(4);
  auto edgeCounts = model.distances.counts;
  // Only edges within one colour have disjoint endpoints. Stream short
  // colours together in their original order, with one lane for the run.
  constexpr U parallelEdges = 192;
  std::vector<Vec3> clearancePose;
  std::function<void(const float *, U)> hostPoll;
  if (host) gpu = deformable_cpu(workers, clearancePose, hostPoll);
  auto &device = *gpu;
  std::cerr << device.limits().device << "\n";
  // A full colour needs a grid barrier. Adjacent small colours can
  // share one workgroup and read their row counts from the same table.
  constexpr U width = 64;
  std::vector<U> colourOffsets;
  U cursor = 0;
  for (size_t i = 0; i < edgeCounts.size();) {
    U limit = cursor < first ? first : cursor < end ? end : U(edges.size());
    U span = edgeCounts[i];
    size_t first = i++;
    if (small && (workers == 1 || span < parallelEdges)) {
      while (i < edgeCounts.size() && (workers == 1 || edgeCounts[i] < parallelEdges))
        span += edgeCounts[i++];
      cursor += span;
      edgeCounts[colourOffsets.size()] = span;
      colourOffsets.push_back(0);
      continue;
    }
    if (!host && edgeCounts[first] && edgeCounts[first] <= width)
      while (i < edgeCounts.size() && i - first < 16 && edgeCounts[i] && edgeCounts[i] <= width && cursor + span < limit)
        span += edgeCounts[i++];
    cursor += span;
    U offset = 1;
    if (i > first + 1) {
      offset = U(elements.size());
      elements.insert(elements.end(), edgeCounts.begin() + first, edgeCounts.begin() + i);
    }
    U count = std::accumulate(edgeCounts.begin() + first, edgeCounts.begin() + i, 0u);
    edgeCounts[colourOffsets.size()] = count;
    colourOffsets.push_back(offset);
  }
  edgeCounts.resize(colourOffsets.size());
  // Bindings must be nonempty even if all endpoints are prescribed.
  if (edges.empty()) edges.emplace_back();
  Batch f(device, source.progress);
  std::vector<Id> ids;
  std::vector<Solid> solids;
  std::vector<Vec3> prev(bodies);
  std::vector<Quat> q0(bodies);
  auto &next = motion.positions;
  auto &q1 = motion.rotations;
  struct Boundary {
    Vec3 a, b, c;
    U body, escape = 0;
    float radius = 0;
  };
  struct Pose {
    Vec3 pos;
    Quat q;
  };
  std::vector<Boundary> boundary;
  std::vector<Pose> poses(std::max(1u, 2 * bodies));
  U local = 0;
  for (U i = 0; i < bodies; i++) {
    auto collider = source.collider(prev[i], q0[i]);
    prev[i] = sub(prev[i], model.origin);
    auto &s = collider.shape;
    const auto &kind = s.kind;
    if (kind == "MESH")
      local = 16384;
    if (kind == "BOX") {
      Vec3 corner[8];
      for (U j = 0; j < 8; j++)
        for (U k = 0; k < 3; k++)
          corner[j][k] = (j & (1 << k)) ? s.data[k] : -s.data[k];
      for (U j = 0; j < 3; j++) {
        U u = 1 << ((j + 1) % 3), v = 1 << ((j + 2) % 3);
        for (U a : {0u, 1u << j}) {
          boundary.push_back({corner[a], corner[a + u], corner[a + v], i});
          boundary.push_back(
              {corner[a + u + v], corner[a + u], corner[a + v], i});
        }
      }
    } else if (kind == "MESH") {
      std::vector<Boundary> mesh;
      for (U j = 0; j < s.data.size(); j += 9) {
        auto point = [&](U k) {
          return Vec3{s.data[k], s.data[k + 1], s.data[k + 2]};
        };
        mesh.push_back({point(j), point(j + 3), point(j + 6), i});
      }
      // Preorder with escape indices permits stackless traversal. A rigid
      // transform preserves the local bounding sphere of each subtree.
      auto tree = [&](auto &self, U first, U end) -> void {
        if (end - first <= 8) {
          boundary.insert(boundary.end(), mesh.begin() + first,
                          mesh.begin() + end);
          return;
        }
        Vec3 lo = mesh[first].a, hi = lo;
        for (U j = first; j < end; j++) {
          for (auto point : {mesh[j].a, mesh[j].b, mesh[j].c})
            for (U k = 0; k < 3; k++) {
              lo[k] = std::min(lo[k], point[k]);
              hi[k] = std::max(hi[k], point[k]);
            }
        }
        auto span = sub(hi, lo);
        auto axis = std::max_element(span.begin(), span.end()) - span.begin();
        Vec3 center{};
        for (U k = 0; k < 3; k++)
          center[k] = lo[k] + span[k] * .5f;
        U node = boundary.size(), mid = first + (end - first) / 2;
        boundary.push_back({center, center, center, i, 0, .5f * length(span)});
        auto centroid = [&](const Boundary &t) {
          return t.a[axis] + t.b[axis] + t.c[axis];
        };
        std::stable_sort(
            mesh.begin() + first, mesh.begin() + end,
            [&](auto &l, auto &r) { return centroid(l) < centroid(r); });
        self(self, first, mid);
        self(self, mid, end);
        boundary[node].escape = boundary.size();
      };
      tree(tree, 0, mesh.size());
    } else {
      boundary.push_back({{}, {}, {}, i, 0, s.data[0]});
    }
    ids.push_back(i + 1);
    solids.push_back(
        {i + 1, f.assets.insert(encode_shape(s)), one, collider.open ? .0002f : 0.f});
  }
  // A walk visits each of the 2m-1 nodes at most once. Retain a single
  // cursor per lane, independent of the number of overlaps.
  constexpr U contactSlice = 16384;
  constexpr U cursorWords = contactSlice;
  const U balls = std::any_of(fabrics.begin(), fabrics.end(),
                              [](const Fabric &f) { return f.ballCount != 0; }) ? n : 0;
  const U capacity = std::max(m, balls);
  p.nodeLimit = quality && capacity <= 4096 ? 2 * capacity : 4096;
  const U maxRounds = (2 * capacity - 1 + p.nodeLimit - 1) / p.nodeLimit;
  const U samples = bodies ? n + 4 * m : n;
  const auto &limits = device.limits();
  // Admission includes the largest continuation arena. A longer search
  // reuses those lanes, so contact storage never depends on fold density.
  Demand demand;
  auto charge = [&](Cost cost) {
    demand.host += cost.host;
    demand.device += cost.device;
  };
  // One admitted upload buffer. Drain before reuse, including when
  // collider dispatches stage many small aligned parameter records.
  uint64_t stageBytes = 1 << 20;
  uint64_t largest = 0;
  auto reserve = [&](uint64_t bytes, Memory memory = Memory::device) {
    largest = std::max(largest, bytes);
    if (bytes <= limits.binding_bytes)
      charge(device.cost({bytes, memory}));
  };
  if (bodies) {
    f.service = colliders(f.assets, solids, {.025f, local, 0, 0, samples}, limits);
    charge(estimate(device, f.service->plan(), 0));
    auto uploads = f.service->uploads(0);
    stageBytes = std::max({stageBytes, uploads.bake, uploads.prepare, uploads.points});
    reserve(12, Memory::readback); // required
    reserve(4, Memory::readback);  // subdivisions
    for (auto &[hash, bytes] : f.assets.all())
      reserve(bytes.size(), Memory::upload);
    for (int pose = 0; pose < 2; ++pose)
      for (auto stride : {sizeof(Id), sizeof(Vec3), sizeof(Quat), sizeof(Vec3), sizeof(U)})
        reserve(stride * bodies, Memory::upload);
  }
  p.wallCount = boundary.size();
  if (boundary.empty())
    boundary.emplace_back();
  // Sort once in rest space. Only the topology is fixed. Every contact interval
  // refits the tree to the actual swept positions, including moving pins.
  p.leaves = m;
  // Partition in physical units. Normalizing a shallow wrinkle to the
  // full extent of a sheet produces long, overlapping subtrees. Match
  // each partition to the actual leaf count under its heap child.
  std::vector<U> order(m);
  auto buildOrder = [&](U *dest, U size, const std::vector<Vec3> &centres, bool point) {
    std::vector<U> counts(2 * size, 1);
    for (U i = size - 1; i; --i)
      counts[i] = counts[2 * i] + counts[2 * i + 1];
    std::vector<U> ids(size);
    std::iota(ids.begin(), ids.end(), 0u);
    auto partition = [&](auto &self, U node, U first) -> void {
      if (node >= size) {
        dest[node - size] = ids[first];
        return;
      }
      auto end = first + counts[node], mid = first + counts[node * 2];
      Vec3 lo = centres[ids[first]], hi = lo;
      for (U i = first + 1; i < end; ++i)
        for (U k = 0; k < 3; ++k) {
          lo[k] = std::min(lo[k], centres[ids[i]][k]);
          hi[k] = std::max(hi[k], centres[ids[i]][k]);
        }
      auto span = sub(hi, lo);
      U k = std::max_element(span.begin(), span.end()) - span.begin();
      std::nth_element(ids.begin() + first, ids.begin() + mid,
                       ids.begin() + end, [&](U a, U b) {
                         auto i = owner[point ? a : faces[3 * a]], j = owner[point ? b : faces[3 * b]];
                         if (i != j)
                           return i < j;
                         if (centres[a][k] != centres[b][k])
                           return centres[a][k] < centres[b][k];
                         return a < b;
                       });
      self(self, 2 * node, first);
      self(self, 2 * node + 1, mid);
    };
    partition(partition, 1, 0);
  };
  {
    std::vector<Vec3> centres(m);
    for (U t = 0; t < m; ++t)
      for (U k = 0; k < 3; ++k)
        centres[t][k] = (x[faces[3 * t]][k] + x[faces[3 * t + 1]][k] +
                         x[faces[3 * t + 2]][k]) / 3;
    buildOrder(order.data(), m, centres, false);
  }
  // Clearance consumes the face permutation alone. Append the point
  // permutation only in the uploaded column. Both refits reuse one heap.
  std::vector<U> permutation;
  if (balls) {
    permutation = order;
    permutation.resize(m + balls);
    buildOrder(permutation.data() + m, balls, x, true);
  }
  std::vector<Vec3> sweepStart;
  // Describe each binding once for both admission and allocation.
  struct Slot {
    size_t count;
    U stride;
    const void *source = nullptr;
    Memory memory = Memory::device;
    View *view = nullptr;
  };
  auto column = [](auto &v) {
    return Slot{v.size(), sizeof(v[0]), v.data(), Memory::upload};
  };
  auto initial = [](auto &v, View &view) {
    return Slot{v.size(), sizeof(v[0]), v.data(), Memory::device, &view};
  };
  // The shared force evaluator reads the current substep position and
  // velocity. Analytic fields have no host texture samples.
  View records, payload, loads, receivers, hostSamples, fieldPoints;
  if (p.fields) {
    world::warm_forces(device);
    reserve(16);
    reserve(128ull * p.fields);
    reserve(256ull * p.fields);
    reserve(16ull * n * p.fields);
  }
  std::vector<float> far(samples, 1e20f);
  std::vector<Vec3> empty(samples);
  View pos, velocity, pinStart, pinEnd, materials, transforms, support;
  const U blocks = model.blocks.size(), chambers = model.chambers.size();
  if (!blocks) model.blocks.emplace_back();
  auto &links = model.links;
  const U linkCount = U(links.size());
  motion.links.resize(linkCount);
  static_assert(sizeof(Link) == 27 * sizeof(U));
  // Link section contains tick, row offset, chamber map, order, shape map and step count.
  const U linkSection = U(elements.size());
  U independent = 0, coupled = 0, junctions = 0;
  View extension;
  if (linkCount) {
    std::vector<U> degree(n);
    elements[2] = linkSection;
    const bool shape = std::any_of(links.begin(), links.end(), [](auto &r) {
      return r.kind == LinkKind::shape;
    });
    const U chamberMap = linkSection + 11, shapeMap = chamberMap + chambers;
    elements.resize(shapeMap + (shape ? n : 0));
    elements[linkSection+2] = chamberMap;
    elements[linkSection+4] = shape ? shapeMap : 0;
    auto &offsets = model.linkOffsets;
    auto &ids = model.linkIds;
    auto adjacent = [&](const Link &r) {
      // An elastic weld joining copies of the same bind corner is a
      // seam until it breaks. A spring spanning open space is not.
      return r.kind < LinkKind::volume && r.b != UINT32_MAX &&
             (!r.compliance || (r.kind == LinkKind::weld && x[r.a] == x[r.b]));
    };
    if (contacts && std::any_of(links.begin(), links.end(), adjacent)) {
      offsets.assign(n + 1, 0);
      for (auto &r : links) {
        if (!adjacent(r)) continue;
        ++offsets[r.a + 1];
        ++offsets[r.b + 1];
      }
      std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
      ids.resize(offsets.back());
      auto next = offsets;
      for (U id = 0; id < linkCount; ++id) {
        auto &r = links[id];
        if (!adjacent(r)) continue;
        ids[next[r.a]++] = id;
        ids[next[r.b]++] = id;
      }
      elements[linkSection+6] = U(elements.size());
      elements.insert(elements.end(), offsets.begin(), offsets.end());
      elements.insert(elements.end(), ids.begin(), ids.end());
      demand.host += (2 * offsets.size() + ids.size()) * sizeof(U);
    }
    std::vector<bool> live(linkCount);
    if (!model.anchors.empty()) {
      elements[linkSection+7] = elements.size();
      elements.resize(elements.size()+18);
      reserve(sizeof(Vec3), Memory::readback);
      for (auto &anchor : model.anchors) live[anchor.row] = true;
    }
    elements[linkSection+3] = U(elements.size());
    for (U id = 0; id < linkCount; ++id) {
      auto &r = links[id];
      if (r.kind == LinkKind::shape) {
        CHECK(!elements[shapeMap + r.a]);
        elements[shapeMap + r.a] = id + 1;
        continue;
      }
      if (r.kind == LinkKind::volume) {
        CHECK(r.a < chambers && !elements[chamberMap + r.a]);
        elements[chamberMap + r.a] = id + 1;
        continue;
      }
      if (live[id]) continue;
      ++degree[r.a];
      if (r.b != UINT32_MAX) ++degree[r.b];
    }
    // Independent rows can commit directly. Connected rows read one
    // common predictor and scatter via a gather at each incident point.
    std::vector<U> shared;
    for (U id = 0; id < linkCount; ++id) {
      auto &r = links[id];
      if (live[id] || r.kind >= LinkKind::volume) continue;
      if (degree[r.a] > 1 || (r.b != UINT32_MAX && degree[r.b] > 1))
        shared.push_back(id);
      else {
        elements.push_back(id);
        ++independent;
      }
    }
    coupled = shared.size();
    if (coupled) {
      elements.insert(elements.end(), shared.begin(), shared.end());
      U impulses = elements.size();
      elements[linkSection+8] = impulses;
      elements.resize(impulses + 5ull*linkCount);
      std::map<U, std::vector<U>> incident;
      for (U id : shared) {
        auto &r = links[id];
        incident[r.a].push_back(id);
        if (r.b != UINT32_MAX) incident[r.b].push_back(id);
      }
      U base = elements.size();
      elements[linkSection+9] = base;
      reserve(sizeof(U), Memory::readback);
      elements.resize(base + 9*incident.size());
      for (auto &[v, rows] : incident) {
        U slot = base + 9*junctions++;
        elements[slot] = v;
        elements[slot+1] = elements.size();
        for (auto id : rows) {
          elements[impulses+5*id+(links[id].a == v ? 3 : 4)] = slot+3;
          elements.push_back(id);
        }
        elements[slot+2] = elements.size();
      }
    }
    elements[linkSection+1] = U(elements.size());
    elements.resize(elements.size() + 27ull * linkCount);
  }
  std::vector<U> tetOrder, tetCounts, starCounts;
  U starBase = 0, starCount = 0;
  std::vector<Vec3> bindGradients;

  if (!model.tets.empty()) {
    Coloring colors(n);
    std::vector<std::vector<U>> groups;
    for (U i = 0; i < model.tets.size(); ++i) {
      U color = colors.reserve(model.tets[i].vertices.data(), 4);
      if (color == groups.size()) groups.emplace_back();
      groups[color].push_back(i);
    }
    // Only plastic cells evolve their inverse rest basis.
    elements.push_back(model.plastic != 0);
    elements[0] = elements.size();
    static_assert(sizeof(Tet) == 16*sizeof(U));
    elements.resize(elements.size() + model.tets.size()*16);
    U offset = elements[0];
    for (auto &group : groups) {
      tetCounts.push_back(group.size());
      for (U i : group) {
        tetOrder.push_back(i);
        Tet cell = model.tets[i];
        cell.shear *= .5f;
        cell.bulk = std::min(cell.bulk, model.tets[i].shear);
        std::memcpy(elements.data()+offset, &cell, sizeof(Tet));
        offset += 16;
      }
    }
    if (small) tetCounts = {U(model.tets.size())};
    starBase = U(elements.size());
    // Dual volume quadrature with the centre as translation-invariant origin.
    struct Star {
      double volume = 0, shear = 0, bulk = 0;
      std::map<U, std::array<double, 3>> gradient;
    };
    std::vector<Star> stars(n);
    for (auto &tet : model.tets) {
      for (U centre : tet.vertices) {
        auto &star = stars[centre];
        star.volume += tet.volume;
        star.shear += tet.volume * tet.shear;
        star.bulk += tet.volume * tet.bulk;
        for (U k = 0; k < 3; ++k)
          for (U j = 0; j < 3; ++j) {
            double g = double(tet.volume) * tet.inverse[k][j];
            star.gradient[tet.vertices[j+1]][k] += g;
            star.gradient[tet.vertices[0]][k] -= g;
          }
      }
    }
    Coloring starColors(n);
    groups.clear();
    for (U i = 0; i < n; ++i) {
      if (!stars[i].volume) continue;
      std::vector<U> ids;
      for (auto &entry : stars[i].gradient) ids.push_back(entry.first);
      U color = starColors.reserve(ids.data(), U(ids.size()));
      if (color == groups.size()) groups.emplace_back();
      groups[color].push_back(i);
    }

    elements.resize(starBase+n);
    auto scalar = [&](float value) {
      U bits;
      std::memcpy(&bits, &value, sizeof(bits));
      elements.push_back(bits);
    };
    U total = 0;
    for (auto &group : groups) {
      starCounts.push_back(U(group.size()));
      for (U i : group) {
        auto &star = stars[i];
        elements[starBase+total++] = U(elements.size());
        elements.push_back(i);
        elements.push_back(U(star.gradient.size()));
        scalar(float(star.volume/4));
        float shear = float(star.shear/star.volume), bulk = float(star.bulk/star.volume);
        scalar(.5f*shear);
        scalar(bulk-std::min(bulk,shear));
        for (auto &[id, g] : star.gradient) {
          elements.push_back(id);
          Vec3 bind{};
          for (U j = 0; j < 3; ++j) scalar(bind[j] = float(g[j]/star.volume));
          if (model.plastic && !pinnedSolid) bindGradients.push_back(bind);
        }
      }
    }
    starCount = total;
    if (small) starCounts = {total};
    if (pinnedSolid) {
      tetCounts.clear();
      starCounts.clear();
    }
  }
  rigid::Solver::Skin skin{};
  std::vector<Vec3> projected, speeds;
  if (!model.freeBodies.empty()) {
    skin.origin = model.origin;
    skin.inverseMass = w.data();
    skin.offsets = offset.data();
    skin.incident = incident.data();
    skin.triangles = faces.data();
    for (int i = 0; i < 3; ++i) reserve(12ull*n, Memory::readback);
    demand.host += 24ull*n + 7ull*m*(sizeof(rigid::Solver::Feature)+128);
    projected.resize(n);
    speeds.resize(n);
    std::vector<std::pair<U,U>> pairs;
    pairs.reserve(6ull*m);
    for (U j = 0; j < 3*m; ++j) {
      U a = faces[j], b = faces[j%3 == 2 ? j-2 : j+1];
      pairs.emplace_back(a,a);
      if (a != b) pairs.emplace_back(std::min(a,b),std::max(a,b));
    }
    std::sort(pairs.begin(),pairs.end());
    pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
    for (auto [a,b] : pairs) {
      auto &mat = fabrics[owner[a]];
      skin.features.push_back({a,b,b,mat.shell,mat.friction});
    }
    for (U j = 0; j < 3*m; j += 3) {
      U a = faces[j], b = faces[j+1], c = faces[j+2];
      if (a == b || b == c || a == c) continue; // guide segment
      auto &mat = fabrics[owner[a]];
      skin.features.push_back({a,b,c,mat.shell,mat.friction});
    }
    for (auto &a : model.anchors) {
      U point = model.links[a.row].a;
      // An interior anchor can bind an entire incident triangle across
      // a surface, even on a second member of a rigid joint.
      auto bind = [&](U body) {
        skin.attached[{body,point}].insert(point);
        for (U j = offset[point]; j < offset[point+1]; ++j)
          for (U k = 0; k < 3; ++k)
            skin.attached[{body,faces[3*incident[j]+k]}].insert(point);
      };
      bind(a.body);
      for (auto &j : model.joints) {
        if (j.a == a.body) bind(j.b);
        if (j.b == a.body) bind(j.a);
      }
    }
  }
  size_t linkBytes = sizeof(Link) * links.size();
  demand.host += linkBytes + linkCount * sizeof(Drive);
  demand.host += model.anchors.size()*sizeof(RigidLink) + model.freeBodies.size()*sizeof(FreeBody)
                 + model.joints.size()*sizeof(LinkSetup);
  for (auto &asset : model.rigidShapes.all()) demand.host += asset.second.size();
  if (linkCount) {
    reserve(linkBytes, Memory::readback);
  }
  if (!chambers) model.chambers.emplace_back();
  View gas, springs;
  const bool solidPlastic = model.plastic && !model.tets.empty();
  std::vector<double> hardening(solidPlastic ? tetOrder.size() : 0);
  demand.host += tetOrder.size()*sizeof(U) + hardening.size()*sizeof(double);
  // Flow each quadrature point independently. Averaging already yielded
  // cell maps would introduce bulk strain even in isochoric simple shear.
  struct DualMetric {
    std::array<Vec3,3> inverse{{{1,0,0},{0,1,0},{0,0,1}}};
    double history = 0;
  };
  std::vector<DualMetric> dual(solidPlastic && !pinnedSolid ? starCount : 0);
  demand.host += dual.size()*sizeof(DualMetric) + bindGradients.capacity()*sizeof(Vec3);
  // Only committed history enters a checkpoint. Each attempt restores the
  // working metrics before projecting, including retries at a finer clock.
  auto committedHardening = hardening;
  auto committedDual = dual;
  std::vector<decltype(Tet::inverse)> committedInverse(hardening.size());
  for (size_t i = 0; i < hardening.size(); ++i) committedInverse[i] = model.tets[i].inverse;
  demand.host += hardening.size()*(sizeof(double)+sizeof(Tet::inverse)) + dual.size()*sizeof(DualMetric);
  auto updateSolid = [&](const float *data) {
    // A restore always repacks the committed state. During an attempt,
    // only metrics which actually flowed need new device rows.
    bool changed = false;
    for (size_t i = 0; i < hardening.size(); ++i) {
      auto &tet = model.tets[tetOrder[i]];
      if (data && !flow(tet, data, hardening[i], model.plastic)) continue;
      changed = true;
      // Preserve the packed cell/dual material split on replay too.
      std::memcpy(elements.data()+elements[0]+16*i+4, &tet.inverse, sizeof(tet.inverse));
    }
    size_t first = 0;
    for (U i = 0; i < dual.size(); ++i) {
      auto &metric = dual[i];
      U base = elements[starBase+i], count = elements[base+1];
      if (data) {
        Gradient gradient{};
        for (U k = 0; k < count; ++k) {
          U id = elements[base+5+4*k];
          for (U j = 0; j < 3; ++j) {
            double delta = data[3*id+j] - data[3*elements[base]+j];
            for (U r = 0; r < 3; ++r)
              gradient[r][j] += delta * bindGradients[first+k][r];
          }
        }
        // Opposing rotations can cancel in a star even while every cell
        // stays positive. Hold history until the averaged map again
        // resolves a positive volume at the precision of the input.
        double det = 0, span = 0;
        for (U r = 0; r < 3; ++r) {
          U j = (r+1)%3, k = (r+2)%3;
          det += gradient[0][r]*(gradient[1][j]*gradient[2][k] - gradient[1][k]*gradient[2][j]);
          for (double v : gradient[r]) span = std::max(span, std::abs(v));
        }
        if (!(det > 6*std::numeric_limits<float>::epsilon()*span*span*span) ||
            !flowMetric(metric.inverse, 1./6, gradient, metric.history, model.plastic)) {
          first += count;
          continue;
        }
      }
      changed = true;
      for (U k = 0; k < count; ++k) {
        Vec3 q{};
        for (U j = 0; j < 3; ++j)
          for (U r = 0; r < 3; ++r)
            q[j] += metric.inverse[j][r]*bindGradients[first+k][r];
        std::memcpy(elements.data()+base+6+4*k, q.data(), sizeof(q));
      }
      first += count;
    }
    return changed;
  };
  const bool yielding = (model.plastic && !solidPlastic) || !model.creases.empty();
  if (yielding) demand.host += 2 * edges.size() * sizeof(PlasticState);
  std::vector<PlasticState> metric(yielding ? edges.size() : 0);
  auto committedMetric = metric;
  auto updateMetric = [&](const float *data) {
    for (size_t i = 0; i < metric.size(); ++i) {
      auto &e = edges[i];
      auto &law = metric[i];
      if (model.plastic) {
        if (data) {
          Vec3 d;
          for (U k = 0; k < 3; ++k) d[k] = data[3*e.a+k] - data[3*e.b+k];
          double strain = double(length(d)) / e.initial - 1;
          // A dashpot alone cannot store elastic energy or yield.
          float compliance = strain < law.set ? e.compression : e.compliance;
          if (compliance > 0)
            law.advance(strain, softBodyYield, 1.0 / model.plastic - 1);
        }
        e.rest = float(e.initial * (1 + law.set));
        if (!(e.rest > 0 && std::isfinite(e.rest)))
          throw Error("softbody.collapse", "Plastic spring collapsed.", "Reduce plasticity.");
      } else if (e.c != UINT32_MAX) {
        auto material = model.creases[owner[e.a]];
        if (!material.yield) continue;
        float lever = 5 * e.limit;
        if (data) {
          // The signed radial gap is 2*lever*sin(dihedral/2).
          auto delta = [&](U j) {
            Vec3 v;
            for (U k = 0; k < 3; ++k) v[k] = data[3*j+k] - data[3*e.c+k];
            return v;
          };
          auto axis = delta(e.d);
          auto normal = [&](Vec3 v) {
            return Vec3{axis[1]*v[2]-axis[2]*v[1], axis[2]*v[0]-axis[0]*v[2],
                        axis[0]*v[1]-axis[1]*v[0]};
          };
          auto a = delta(e.a), b = delta(e.b);
          auto left = normal(a), right = normal(b);
          float l = length(left), r = length(right);
          if (l < 1e-18f || r < 1e-18f) continue;
          Vec3 sum, difference;
          float cosine = 0, side = 0;
          for (U k = 0; k < 3; ++k) {
            sum[k] = left[k]/l + right[k]/r;
            difference[k] = left[k]/l - right[k]/r;
            cosine -= (left[k]/l)*(right[k]/r);
            side += left[k]*b[k];
          }
          Vec3 bisector = cosine < 0 ? normal(sum) : difference;
          float norm = length(bisector), radial = 0;
          for (U k = 0; k < 3; ++k)
            radial += bisector[k] * (a[k] + e.fraction*(b[k]-a[k]) - e.projection*axis[k]);
          float angle = law.fold(std::copysign(std::acos(std::clamp(cosine,-1.f,1.f)), side));
          if (norm > 1e-18f)
            law.advance(std::copysign(radial/(norm*lever), angle), material.yield, material.hardening);
        }
        // Convert the signed plastic set from lever units to metres.
        e.compressionDamping = float(lever * std::clamp(law.set, -2., 2.));
      }
    }
  };
  std::vector<float> history(12ull * chambers);
  size_t historyBytes = history.size() * sizeof(float);
  auto &hair = model.strands;
  const U guides = hair.directors.size();
  auto bits = [](float v) {
    U b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
  };
  U rodSlice = 16384;
  const U guideBase = U(elements.size()) + 2;
  if (guides) {
    elements[1] = guideBase - 2;
    // Section starts with the global point-to-guide lookup offset.
    elements.resize(guideBase + 11 * guides);
    elements[elements[1]] = elements.size();
    elements.resize(elements.size()+n);
    for (U g = 0; g < guides; ++g) {
      U first = hair.offsets[g], end = hair.offsets[g+1], header = guideBase+11*g;
      for (U i = first; i < end; ++i)
        elements[elements[elements[1]]+hair.points[i]] = g+1;
      rodSlice = std::min(rodSlice, 65536u/(end-first-1));
      elements[header] = elements.size();
      elements[header+1] = end-first-1;
      for (U k = 0; k < 3; ++k)
        elements[header+2+k] = elements[header+5+k] = bits(hair.directors[g][k]);
      for (U k = 0; k < 3; ++k)
        elements[header+8+k] = bits(hair.preload[g][k]);
      for (U i = first; i+1 < end; ++i) {
        auto &e = hair.segments[i-g];
        auto joint = i == first ? Strands::Joint{} : hair.joints[i-2*g-1];
        elements.insert(elements.end(), {hair.points[i], hair.points[i+1],
          bits(e.length), bits(e.inertia), bits(e.spin), bits(e.omega),
          bits(joint.direction[0]), bits(joint.direction[1]), bits(joint.direction[2]),
          bits(i == first ? e.inverseEA : joint.bend), bits(joint.twist), bits(joint.restTwist), 0, 0});
      }
    }
  }
  const U rodEnd = U(elements.size());
  CHECK(elements.size() <= UINT32_MAX);
  // One sorted row per lower face ID. Only that face writes the
  // acquisition bit. Both orders of the later walk read the same bit.
  clearance::Crossings open;
  std::vector<clearance::Cut> cuts;
  const bool deferPlanar = frames > 1 && target;
  if (contacts)
    clearance::check(model, order, x, nullptr, 0, &cuts, deferPlanar, nullptr, nullptr,
                     guides || source.growing || !model.tets.empty() ? nullptr : &open);
  if (!open.empty()) {
    std::sort(open.begin(), open.end());
    CHECK(elements.size() + m + 1 + 2 * open.size() <= UINT32_MAX);
    p.crossingBase = U(elements.size());
    elements.resize(elements.size() + m + 1);
    size_t j = 0;
    for (U i = 0; i <= m; ++i) {
      elements[p.crossingBase+i] = U(elements.size());
      while (j < open.size() && open[j][0] == i)
        elements.push_back(open[j++][1]);
    }
  }
  const U acquired = U(elements.size());
  elements.resize(elements.size() + open.size());
  const size_t crossingBytes = open.size() * sizeof(U);
  if (crossingBytes) reserve(crossingBytes, Memory::readback);
  size_t elementBytes = sizeof(U) * elements.size();
  const U materialLimit = model.materialLimit();
  Compression compression;
  if (selfContact && !source.growing && model.baseSteps < materialLimit) {
    U map = linkCount ? elements[linkSection+4] : 0;
    compression.prepare(model, map ? elements.data() + map : nullptr);
    demand.host += compression.rows.capacity() * sizeof(Compression::Row) + compression.incident.capacity();
  }
  demand.host += elementBytes;
  size_t rodBytes = guides ? sizeof(U)*(rodEnd-elements[1]) : 0;
  if (guides) reserve(rodBytes, Memory::readback);
  Contacts c;
  // Segment faces have two distinct corners and no area to carry
  // support links. Their density scratch shares the chamber binding.
  if (guides) elements[elements[1]+1] = pureRods;
  const U graphSize = contacts && !pureRods ? n : 0;
  if (graphSize) elements[3] = elements.size();
  const U manifold = pureRods ? 8*m : 24*m+n;
  // Persistent velocity, plane and (for layers) floor history, followed
  // by the pre-search snapshot and the transient contact graph rows.
  const U supportCount = trackSupport ? n : 0;
  p.rowBase = manifold + 2*n + 3*supportCount;
  const size_t scratch = pureRods ? n : model.blocks.size();
  Slot slots[] = {
      {1, sizeof(p)},
      {samples, 12, nullptr, Memory::device, &pos},
      {quality ? 2 * n : n, 12},
      {n, 12, nullptr, Memory::device, &velocity},
      column(w), yielding ? initial(edges, springs) : column(edges), column(faces), column(fracture.ranges),
      column(incident), column(balls ? permutation : order),
      {2 * capacity, 24}, {n, p.fields ? 20u : 16u, nullptr, Memory::device, &fieldPoints},
      initial(far, c.distance), initial(empty, c.normal), initial(empty, c.velocity),
      initial(x, pinStart), initial(x, pinEnd), column(nodes),
      initial(fabrics, materials), column(owner), column(boundary),
      initial(poses, transforms), {boundary.size(), 96},
      // Direct and inherited supports, ball forces, then
      // the support velocity and plane carried between sweeps.
      {p.rowBase + 3ull * graphSize, 16, nullptr, Memory::device, &support},
      {p.fields ? n : 1u, 28, nullptr, Memory::device, &loads},
      column(model.blocks), column(model.chambers),
      {scratch, pureRods ? 16u : 80u},
      {model.chambers.size(), 48, nullptr, Memory::device, &gas},
      {elements.size() + 6ull * graphSize, sizeof(U), nullptr, Memory::device, &extension},
      // Collider IDs are internal to the point service.
      {samples, 8, nullptr, Memory::device, &c.id}};
  stageBytes = std::max<uint64_t>(stageBytes, elements.size() * sizeof(U));
  for (auto &slot : slots) {
    if (slot.view == &support) continue; // sized after the required storage
    auto bytes = slot.count * slot.stride;
    reserve(bytes, slot.memory);
    if (slot.source && slot.memory == Memory::device)
      stageBytes = std::max<uint64_t>(stageBytes, bytes);
  }
  const size_t supportBytes = 32ull * n + 16ull * supportCount;
  stageBytes = std::max<uint64_t>(stageBytes, supportBytes);
  reserve(supportBytes, Memory::readback);
  if (chambers) reserve(historyBytes, Memory::readback);
  reserve(stageBytes, Memory::upload);
  // Host walks finish in a single pass. Give each density query one
  // cache line of ordered candidate IDs plus a packed position snapshot.
  const U neighbors = host && !small && pureRods && balls ? 19*n : 0;
  float densitySlack = 0;
  if (neighbors) {
    float reach2 = nodes.front().h2;
    for (const auto &node : nodes) reach2 = std::min(reach2, node.h2);
    densitySlack = .25f * std::sqrt(reach2);
  }
  // One count per query followed by bounded lists of heap indices.
  // Large host grooms retain only empty-walk certificates.
  // Authored density queries already own these cursor words.
  // Small host sheets have at most 4096 faces. Keep enough ordered
  // candidates for several layers without changing the rebuild cadence.
  const U nearby = small && !pureRods && contacts ? (trackSupport ? 64 : 16) : 0;
  U certificates = small || (host && pureRods && contacts && !balls) ? (1 + nearby) * m : 0;
  const U requests = host && contacts && !pureRods ? m : 0;

  reserve(12ull * n, Memory::readback);
  reserve(12ull * n, Memory::readback);
  reserve(sizeof(U), Memory::readback);
  auto available = limits.budget - std::min(limits.budget, device.overhead().device);
  // The GPU shares the traversal arena between continuation rounds and
  // single-round neighbour lists. A list includes a count per leaf, a
  // rebuild word and a reference position per vertex. Budget the mandatory
  // storage first so a cache cannot make an otherwise valid mesh too large.
  size_t arena = 1ull + requests + std::max({cursorWords, neighbors, certificates});
  if (!host && trackSupport && !balls) {
    for (U width = 32; width; width /= 2) {
      size_t words = 2ull + (width + 1ull)*m + 3ull*n;
      size_t bytes = sizeof(U)*std::max(arena, words);
      if (bytes > limits.binding_bytes || words > UINT32_MAX) continue;
      size_t required = 16ull*(p.rowBase + 3ull*graphSize);
      if (required > limits.binding_bytes ||
          demand.device + device.cost({bytes, Memory::device}).device +
              device.cost({required, Memory::device}).device > available) continue;
      p.batchSize = width;
      certificates = U(words-1);
      arena = std::max(arena, words);
      break;
    }
  }
  reserve(sizeof(U)*arena);
  // A prefix of four touching pairs takes four normal/face vectors
  // and one packed gap vector. Keep the longest prefix that fits the
  // binding and the remaining device budget. The tree cursor covers
  // the suffix, so capacity never changes which contacts are evaluated.
  for (auto &slot : slots) if (slot.view == &support) {
    for (U groups = trackSupport ? 4 : 0; groups; --groups) {
      const size_t rows = slot.count + 5ull * groups * m;
      const size_t bytes = rows * slot.stride;
      if (bytes > limits.binding_bytes || rows > UINT32_MAX) continue;
      if (demand.device + device.cost({bytes, slot.memory}).device > available) continue;
      p.pairLimit = 4 * groups;
      slot.count = rows;
      break;
    }
    reserve(slot.count * slot.stride, slot.memory);
  }
  if (largest > limits.binding_bytes || demand.device > available)
    throw std::runtime_error(
        "Cloth needs " + std::to_string(demand.device) +
        " device bytes (available " + std::to_string(available) +
        "), largest buffer " + std::to_string(largest) +
        " bytes (limit " + std::to_string(limits.binding_bytes) +
        "). Reduce mesh resolution or use a larger GPU.");
  if (!host) {
    std::vector<Kernel> kernels{kernel(0), kernel(1)};
    if (!edges.empty()) kernels.push_back(kernel(2));
    if (contacts) {
      kernels.push_back(kernel(10));
      kernels.push_back(kernel(5, unpaired));
    }
    if (chambers) kernels.push_back(kernel(14));
    if (balls) kernels.push_back(kernel(18));
    if (!model.tets.empty()) kernels.push_back(kernel(20));
    if (guides) kernels.push_back(kernel(30));
    if (linkCount) kernels.push_back(kernel(40));
    device.warm_group(kernels);
    if (source.progress) source.progress(UINT32_MAX);
  }
  f.staging = device.allocate({stageBytes, Memory::upload});
  p.vertices = n;
  p.solids = bodies;
  if (bodies)
    f.init();
  Pages bindings;
  for (auto &slot : slots) {
    auto view = f.buffer(slot.memory == Memory::upload ? slot.source : nullptr,
                         slot.count, slot.stride);
    if (source.growing && slot.memory == Memory::upload)
      fracture.upload[slot.source] = static_cast<char *>(f.storage.back()->mapped());
    if (slot.source && slot.memory == Memory::device)
      f.step.upload(view, {slot.source, slot.count * slot.stride});
    if (slot.view)
      *slot.view = view;
    if (slot.view != &c.id) {
      if (slot.view == &extension) bindings.emplace_back(); // binding 29 changes on retry
      bindings.push_back(view.pages[0]);
    }
  }
  f.step.upload(extension, {elements.data(), elements.size() * sizeof(U)});
  f.run();
  if (p.fields) {
    f.views["forces/params"] = f.buffer(nullptr, 4, 4);
    records = f.buffer(nullptr, p.fields * 32, 4);
    payload = f.buffer(nullptr, p.fields * 64, 4);
    hostSamples = f.buffer(nullptr, 4 * n * p.fields, 4);
    // Analytic object fields have no owner exclusion. ID words are unused.
    receivers = c.id;
  }
  // The tail of the manifold carries normal support through a stack.
  // Retain it with the velocities, including on retry and restart.
  support.pages[0].offset += 16ull * manifold;
  support.pages[0].bytes = supportBytes;
  std::vector<float> held(supportBytes / sizeof(float));
  const bool stitched = std::any_of(nodes.begin(), nodes.end(),
                                    [](const Node &v) { return v.farPin >= 0; });
  auto persistent = f.storage.size();
  // All host passes in a frame share the same buffers. Record just the
  // parameter stream, retaining its capacity across frames and retries.
  std::vector<Params> passes;
  U rounds = 1;
  bool firstSearch = true;
  float margin = certificates ? fabrics.front().selfGap : 0;
  if ((small && contacts) || p.batchSize) {
    // Size the expanded walk for the querying mesh. A tiny edge on a
    // prescribed collider need not set its width. Both ends of every
    // sweep, including the collider, still have to fit the same margin.
    float shortest = std::numeric_limits<float>::max();
    for (U i = 0; i < n; ++i)
      if (!trackSupport || dynamicSheet[owner[i]]) shortest = std::min(shortest, spacing[i]);
    margin = .32f * shortest;
  }
  auto dispatch = [&](U op, U count, U base = 0, U colours = 1) {
    p.pass = op;
    // Limit a rod slice by segment work as each invocation owns a guide.
    bool contact = op == 10 || op == 19 || op == 50 || op == 56;
    U slice = host ? count : (contact ? contactSlice : 262144);
    if (!host && (op == 30 || op == 31 || op == 32)) slice = rodSlice;
    for (p.start = base; p.start < base + count; p.start += p.count) {
      p.count = std::min(slice, base + count - p.start);
      // The reverse heap refit and validation reduction are serial.
      // Large host grooms retain distinct edge colours, so each group
      // can independently stream a contiguous run of points or rods.
      p.laneWidth = host ? p.count : colours;
      if (host && workers > 1) {
        if (op == 10) p.laneWidth = 8;
        // Most transmission leaves only check a contact flag.
        else if (op == 56) p.laneWidth = 32;
        else if (small && op == 2 && colours) p.laneWidth = 32;
        // Prediction and bounds read the pre-projection and projected
        // poses respectively. Response writes only its own point and
        // reads other moving points through the completed contact graph.
        else if (small && (op == 0 || op == 4) && count >= 160) p.laneWidth = 64;
        else if (small && op == 5 && count >= 256) p.laneWidth = 16;
        else if (!small && op != 58 && op != 62 && op != 3 && op != 31 && op != 43 && op != 44)
          p.laneWidth = op == 30 ? 32 : (op == 19 || op == 50 ? 64 : 256);
      }
      p.rounds = contact ? rounds : 1;
      for (p.roundIndex = 0; p.roundIndex < p.rounds; ++p.roundIndex) {
        if (host) {
          passes.push_back(p);
          // The host walk uses the spare rest clearance slot for its
          // certificate radius. Only the refit pass reads rest clearance.
          if (op == 10) {
            passes.back().batchSize = nearby;
            passes.back().slack = margin;
          }
          // Transmission reads the direct manifold without updating its walk certificate.
          if (op == 56) passes.back().slack = 0;
          if (op == 19 || op == 50) passes.back().slack = densitySlack;
          continue;
        }
        Params args = p;
        if (rounds != 1 || (op == 4 && firstSearch)) args.batchSize = 0;
        if (args.batchSize) args.slack = margin;
        bindings[0] = f.stage(&args, sizeof(args));
        // Keep dependent colours and refit levels in order but share their
        // timestamp pair and submission budget across consecutive slices.
        auto kind = "cloth." + std::to_string(op);
        // Each continuation is a separate bounded chunk, even when the
        // final slice has only one lane and takes hundreds of rounds.
        if (contact || f.commands.empty() || f.commands.back().kind != kind ||
            f.commands.back().commands.size() >= 1024 ||
            f.commands.back().units + p.count > slice)
          f.commands.push_back({kind, 0, {}});
        auto &chunk = f.commands.back();
        chunk.units += p.count;
        U groups = colours > 1 ? 1 : (p.count + width - 1) / width;
        chunk.commands.emplace_back(
            Dispatch{kernel(op, unpaired).entry, {groups, 1, 1}, bindings});
        chunk.commands.emplace_back(Barrier{});
        if (f.commands.size() >= 4096)
          f.run();
      }
    }
  };
  auto flushHost = [&] {
    if (passes.empty()) return;
    // A frame with links and layered contact can outgrow the upload
    // buffer. Keep each sweep together: host walk certificates and the
    // empty-pair decision are local to one executor dispatch.
    const size_t capacity = stageBytes / sizeof(p);
    for (size_t start = 0; start < passes.size();) {
      size_t end = std::min(start + capacity, passes.size());
      if (end < passes.size())
        while (end > start && passes[end-1].begin == passes[end].begin) --end;
      CHECK(end > start);
      U count = U(end - start);
      bindings[0] = f.stage(passes.data() + start, count * sizeof(p));
      f.commands.push_back({"cloth", count,
                            {Dispatch{"cloth_solve", {count, 1, 1}, bindings}}});
      start = end;
    }
    passes.clear();
  };
  auto module = std::make_unique<Deformable>();
  module->freeCount = model.freeBodies.size();
  module->n = n;
  module->links = linkCount;
  module->demand = demand;
  int64_t saved = -1;
  Hash prefix{};
  // Raw playback has no tick index. Keep committed warning ticks with
  // the checkpoint so resuming even at the final tick reports them.
  std::vector<U> overlaps;
  auto overlapNote = [](U tick) {
    return "Frame " + std::to_string(tick + 1) +
           (tick ? ". Check cloth for clipping." : ". Check initial cloth overlap.");
  };
  module->motion = [&](Checkpoint &io) {
    io(saved);
    io(overlaps);
    if (crossingBytes) {
      io.array(elements.data()+acquired, open.size());
      if (io.reading())
        for (size_t i = acquired; i < elements.size(); ++i)
          Checkpoint::require(elements[i] <= 1);
    }
    if (io.reading()) {
      int64_t previous = -1;
      for (U tick : overlaps) {
        Checkpoint::require(previous < tick && tick <= saved);
        previous = tick;
      }
    }
    if (!compression.rows.empty()) {
      io(compression.next);
      Checkpoint::require(compression.next <= materialLimit);
    }
    if (linkCount) io.array(links.data(), links.size());
    if (solidPlastic) {
      io.array(committedHardening.data(), committedHardening.size());
      for (auto &inverse : committedInverse) io(inverse);
      for (auto &metric : committedDual) {
        io(metric.inverse);
        io(metric.history);
      }

    }
    io(prefix);
    source.cursor(io);
    io.array(x.data(), n);
    io.array(held.data(), held.size());
    // Prediction also reads face keys for prescribed surfaces and rods.
    if (io.reading()) {
      for (U i = 0; i < n; ++i) {
        float key = held[4ull*(n+i)+3];
        Checkpoint::require(key >= 0 && key <= m+1 && key == std::floor(key));
      }
    }
    if (yielding) {
      io.array(committedMetric.data(), committedMetric.size());
    }
    if (chambers) io.array(history.data(), history.size());
    if (guides) {
      io.array(elements.data()+elements[1], rodBytes/sizeof(U));
      if (io.reading())
        for (U g = 0; g < guides; ++g)
          std::memcpy(hair.directors[g].data(), elements.data()+guideBase+11*g+5, sizeof(Vec3));
    }
    io.array(prev.data(), bodies);
    io.array(q0.data(), bodies);
  };
  module->sample = [&](Context &ctx) {
    if (source.progress) source.progress(U(ctx.next.tick.k));
    auto &state = ctx.next.tables.at("cloth");
    state.resize(n);
    auto publishLinks = [&] {
      if (!linkCount) return;
      auto &out = ctx.next.tables.at("constraints");
      out.resize(linkCount);
      for (U i = 0; i < linkCount; ++i) {
        auto &r = links[i];
        // Release after solving up to this exact frame boundary, even
        // on the initial or final frame. Keep the last support reading.
        U tick = ctx.previous ? U(ctx.previous->tick.k + 1) : 0;
        if (!r.cause && r.release == tick) {
          r.cause = 1;
          r.tick = tick;
          r.fraction = tick ? 1.f : 0.f;
        }
        out.get<U>("cause", 1)[i] = r.cause;
        out.get<int64_t>("tick", 1)[i] = r.tick;
        out.get<float>("fraction", 1)[i] = r.fraction;
        out.get<float>("load", 1)[i] = r.load;
        out.get<float>("strain", 1)[i] = r.extension;
        out.get<U>("substep", 1)[i] = r.step;
        out.get<U>("steps", 1)[i] = r.steps;
      }
    };
    auto publish = [&](const void *points) {
      auto *local = state.get<float>("local", 3);
      std::memcpy(local, points, 12ull * n);
      auto *world = state.get<float>("P", 3);
      for (U i = 0; i < n; ++i) {
        // An X continuation starts at its authored pose, not its bind pose.
        bool authored = pin[i] || (!ctx.previous && x[i] == sub(motion.targets[i], model.origin));
        for (U k = 0; k < 3; ++k)
          world[3 * i + k] = authored ? motion.targets[i][k]
                                      : local[3 * i + k] + model.origin[k];
      }
    };
    if (!ctx.previous) {
      if (contacts && !model.freeBodies.empty()) projected = x;
      if (contacts && (clearance::untangle(model, order, deferPlanar, cuts, open) || !open.empty()))
        ctx.next.warnings.push_back(overlapNote(0));
      publishLinks();
      if (!model.freeBodies.empty()) {
        auto &anchors = ctx.next.tables.at("anchors");
        publishBodies(model, anchors, nullptr);
        if (contacts && projected != x) {
          // Repair precedes integration. Certify the entire displacement
          // against the authored rigid poses before publishing frame zero.
          skin.start = projected.data();
          skin.position = x.data();
          skin.before.clear();
          if (!freeWorld(model, anchors, 1, 1 / fps)->separated(skin))
            throw core::Error("cloth.overlap", "Cannot certify garment repair clearance from a free rigid body.",
                              "Separate the garment and rigid body before baking.");
        }
      }
      publish(x.data());
      std::memcpy(state.data(1), v.data(), 12ull * n);
      return;
    }
    auto &last = ctx.previous->tables.at("cloth");
    CHECK(last.count() == n);
    motion.fields = {};
    source.sample(motion);
    bool breakable = false;
    if (linkCount) {
      elements[linkSection] = U(ctx.previous->tick.k + 1);
      for (U i = 0; i < linkCount; ++i) {
        links[i].start = links[i].end;
        links[i].end = motion.links[i];
      }
      for (U j = 0; j < coupled; ++j) {
        auto &r = links[elements[elements[linkSection+3]+independent+j]];
        if (!r.cause && (r.start.force || r.end.force || r.start.strain || r.end.strain)) {
          breakable = true;
          break;
        }
      }
      std::memcpy(elements.data() + elements[linkSection+1], links.data(), linkBytes);
    }
    for (U g = 0; g < guides; ++g)
      for (U k = 0; k < 3; ++k) {
        U a = guideBase + 11*g + 2+k;
        U tip = hair.points[hair.offsets[g]+1];
        if (pin[tip] || nodes[tip].targeted()) elements[a] = elements[a+3];
        elements[a+3] = bits(hair.directors[g][k]);
      }
    for (auto &position : next)
      position = sub(position, model.origin);
    if (p.fields) {
      auto &batchFields = motion.fields;
      f.step.upload(records, {batchFields.records.data(), batchFields.records.size()});
      if (!batchFields.payload.empty())
        f.step.upload(payload, {batchFields.payload.data(), batchFields.payload.size()});
    }
    f.step.upload(materials, {fabrics.data(), sheets * sizeof(Fabric)});
    // Hard pins follow a linear segment throughout this tick. Use its
    // derivative for field samples and the published
    // velocity, including the first substep and replay after restart.
    std::memcpy(v.data(), last.data(1), 12ull * n);
    f.step.upload(pinStart, {x.data(), 12ull * n});
    // Keep both ends in solver coordinates. At rest the first authored
    // displacement can disambiguate coincident surfaces moving apart.
    bool initial = contacts && !ctx.previous->tick.k;
    // A fully prescribed standalone panel can still move. Blender's
    // auxiliary collision objects do not need collider-collider checks.
    bool movingPins = false;
    for (U i = 0; contacts && i < n; ++i)
      if (pin[i] && (model.isCloth(owner[i]) ||
                     (model.modifierSheet == UINT32_MAX && x[i] != sub(motion.targets[i], model.origin)))) {
        movingPins = true;
        break;
      }
    if (initial || movingPins) sweepStart = x;
    // Quality bounds the contact interval. Resolve internal elastic
    // forces at the finer stability rate within each swept interval.
    // Limit each linear sweep to five material steps.
    // Prescribed cells with links still need the authored clock for break events.
    U baseSteps = pinnedSolid && !solidPlastic && model.links.empty() ? 1 : model.baseSteps;
    // Use the same chamber-to-track mapping as the pressure kernel. A
    // volume track replaces the material target for the whole interval.
    U contactSteps = model.contactSteps;
    for (U i = 0; i < chambers; ++i) {
      const auto &ch = model.chambers[i];
      U id = linkCount ? elements[elements[linkSection+2]+i] : 0;
      float firstTarget = id ? links[id-1].start.rest : ch.target;
      float lastTarget = id ? links[id-1].end.rest : ch.target;
      double required = model.chamberRates[i].required(ch, fabrics[owner[ch.root]],
                                                       firstTarget, lastTarget, fps);
      U rate = admitSteps(required, materialLimit);
      baseSteps = std::max(baseSteps, rate);
      contactSteps = std::max(contactSteps, rate);
    }
    // Gas can reverse the motion inside a sweep. Count its rate with
    // the membrane's before allowing five material steps per sweep.
    U sweeps = (contactSteps + 4) / 5;
    U steps = quality ? std::max(quality, sweeps) : baseSteps;
    for (U i = 0; i < n; i++)
      if (pin[i] || nodes[i].targeted()) {
        auto start = x[i];
        x[i] = sub(motion.targets[i], model.origin);
        if (pin[i])
          for (U k = 0; k < 3; ++k)
            v[i][k] = (x[i][k] - start[k]) * fps;
        if (prescribedOnly) continue;
        // Bound the strain imposed by a moving boundary before a sweep.
        // Prescribed collision meshes impose no internal strain.
        // Resolve them at the smallest combined object clearance.
        auto sheet = owner[i];
        float travel = length(sub(x[i], start)) /
                       (!quality || dynamicSheet[sheet] ? .15f * spacing[i]
                                                       : minShell + fabrics[sheet].shell);
        steps = std::max(steps, admitSteps(travel, model.maxSteps));
      }
    for (auto &r : links) {
      // Only an exact coincidence imposes the full target travel.
      // Compliant links and slack stitches follow the free-motion bound.
      if (r.cause || r.kind >= LinkKind::volume || r.b != UINT32_MAX ||
          r.compliance || r.start.rest || r.end.rest || !w[r.a] ||
          (!r.start.strength && !r.end.strength)) continue;
      float travel = length(sub(r.end.target, r.start.target)) / (.15f * spacing[r.a]);
      if (!(travel <= model.maxSteps))
        throw Error("constraint.travel", "Attachment travel exceeds the contact step budget.",
                    "Reduce target travel per frame or increase the sampling rate.");
      steps = std::max(steps, U(std::ceil(travel)));
    }
    if (initial) {
      float range = small && sheets == 1 ? .5f * *std::min_element(spacing.begin(), spacing.end()) : 0;
      float gap = clearance::check(model, order, sweepStart, nullptr, range, nullptr, false, nullptr, &open);
      float scale = 1;
      for (auto &v : sweepStart)
        for (float a : v) scale = std::max(scale, std::abs(a));
      p.slack = gap - fabrics[0].selfGap - .0001f - 64 * std::numeric_limits<float>::epsilon() * scale;
      // Moving pins reuse sweepStart on later frames. Keep the pose paired with slack.
      if (!open.empty()) p.slack = 0;
      if (small && p.slack > 0) clearancePose = sweepStart;
    }
    // A long linear sweep can miss a reversal inside a fold. Apply the
    // same travel criterion as for pins to the free cloth using the
    // last committed velocities. Dense cloth can need even finer steps.
    auto motionSteps = [&](const Vec3 *speed, U trialSteps = 0) {
      float travel = 0;
      for (U i = 0; i < n; ++i) {
        if (pin[i])
          continue;
        float rate = length(speed[i]);
        if (model.surface.closed[i] != UINT32_MAX) {
          // A translating shell sweeps a straight segment even at
          // its thin hems. Bound changes of each material edge instead.
          // Prescribed ends have their own travel bound above.
          for (U j = offset[n + 1 + i]; j < offset[n + 2 + i]; ++j) {
            U u = incident[j];
            float l = length(sub(nodes[i].rest, nodes[u].rest));
            travel = std::max(travel, length(sub(speed[i], speed[u])) / (.15f * l));
          }
        } else if (!solidSheet[owner[i]] || bodies) {
          // Procedural colliders sample endpoints, so translation
          // still controls their sampling rate even on a solid.
          travel = std::max(travel, rate / (.15f * (source.growing ? spacing[i] : yarn[i])));
        }
        // Keep a cached mesh plane local to the cloth shell. Once each
        // elastic step has its own sweep, no plane is extrapolated and
        // a tiny collision distance need not drive the elastic clock.
        if (sheets > 1)
          travel = std::max(travel, std::min(baseSteps * fps, rate / std::max(model.supportSpan, fabrics[owner[i]].shell)));
      }
      // As for closed shells, translation does not strain a solid.
      // Bound relative travel on all six edges, including interior
      // edges without dashpots. The collider sweeps still see the full
      // trajectories and the support span above limits plane reuse.
      for (const auto &tet : model.tets) {
        for (U j = 1; j < 4; ++j) {
          U a = tet.vertices[j];
          for (U k = 0; k < j; ++k) {
            U b = tet.vertices[k];
            if (pin[a] && pin[b]) continue;
            auto relative = sub(pin[a] ? v[a] : speed[a], pin[b] ? v[b] : speed[b]);
            float rest = length(sub(nodes[a].rest, nodes[b].rest));
            travel = std::max(travel, length(relative) / (.15f * rest));
          }
        }
      }
      // Keep the travel bound on deformation across short diagonals.
      // The pin velocity comes from this frame's prescribed targets.
      for (U j : shortShear) {
        const auto &e = edges[j];
        travel = std::max(travel, length(sub(pin[e.a] ? v[e.a] : speed[e.a],
                                             pin[e.b] ? v[e.b] : speed[e.b])) / (.15f * e.initial));
      }
      const auto demand = travel / fps;
      U required = admitSteps(demand, model.maxSteps, "velocity");
      // Travel admission targets 15% of a local yarn per sweep.
      // Check a whole yarn of travel on the unrounded demand. Rounding
      // to a step count first would reject motion just below one yarn.
      if (trialSteps && demand * .15f > trialSteps)
        throw Error("deformable.steps", "Cloth is accelerating too fast to follow safely (" +
                    std::to_string(required) + " substeps required).",
                    "Slow the motion or wind here. Reduce collision distances where layers are squeezed.",
                    "velocity");
      return required;
    };
    const bool boundMotion = quality && (contacts || balls || rigidContact);
    if (boundMotion) {
      U required = motionSteps(static_cast<const Vec3 *>(last.data(1)));
      if (required > steps) {
        U stride = std::max(1u, baseSteps / required);
        steps = std::max(required, (baseSteps + stride - 1) / stride);
      }
    }
    f.step.upload(pinEnd, {x.data(), 12ull * n});
    for (U i = 0; i < bodies; i++) {
      poses[2 * i] = {prev[i], q0[i]};
      poses[2 * i + 1] = {next[i], q1[i]};
    }
    if (bodies) {
      f.step.upload(transforms, {poses.data(), poses.size() * sizeof(Pose)});
      auto a = f.pose(ids, prev, q0), b = f.pose(ids, next, q1);
      auto sweep = f.service->prepare(f.step, {a, b, 1 / fps, {}});
      auto required = f.read<U>(sweep.required);
      auto travel = f.read<float>(sweep.travel);
      f.run();
      CHECK(required[0] <= local);
      steps = std::max(steps, world::Sweep::subdivisions(*travel));
      prev = next;
      q0 = q1;
    }
    admitSteps(std::max(steps, baseSteps), model.maxSteps);
    // Replay from the immutable world columns. Authored motion and the
    // prepared collider sweep stay resident across attempts.
    // Overflow changes only the number of traversal rounds. Replay
    // the identical integration schedule even for a long through-hit.
    // A full material schedule can still combine steps in one sweep.
    // Try one sweep per material step before shortening dt any further.
    auto finer = [&](U elapsed) {
      return std::min(steps < materialLimit ? materialLimit : model.maxSteps, 2 * elapsed);
    };
    uint64_t attempted = 0;
    auto fitsTrial = [&](U count) {
      return count <= materialLimit || attempted + count <= model.maxSteps;
    };
    U refinement = compression.next;
    steps = std::max(steps, refinement);
    rounds = 1;
    const U initialVisits[] = {0, 1};
    auto inputs = f.storage.size();
    for (;;) {
      firstSearch = true;
      auto visits = f.buffer(nullptr, 1 + requests + std::max(certificates, rounds > 1 ? cursorWords : neighbors), sizeof(U));
      f.step.upload(visits, {initialVisits, p.batchSize && rounds == 1 ? 2*sizeof(U) : sizeof(U)});
      bindings[29] = visits.pages[0];
      // Keep both minimum rates when rounding to uniform sweeps. If the
      // rounded total exceeds capacity, shorten the sweep and use more.
      // Refresh support before another elastic step can load a stale layer.
      if (trackSupport) steps = std::max(steps, baseSteps);
      const U scheduleLimit = std::max(steps, materialLimit);
      p.stride = std::min((baseSteps + steps - 1) / steps, scheduleLimit / steps);
      while ((baseSteps + p.stride - 1) / p.stride * p.stride > scheduleLimit)
        --p.stride;
      steps = std::max(steps, (baseSteps + p.stride - 1) / p.stride);
      // Charge completed work across replays. Preserve every existing
      // material schedule, including replays of an incomplete manifold.
      // An extended trial must fit in the remaining frame budget.
      if (!fitsTrial(steps))
        throw Error("deformable.steps", "Cloth motion has not settled after repeated attempts at this frame.",
                    "Slow the motion or wind here. Reduce collision distances where layers are squeezed.",
                    "velocity");
      p.dt = 1 / (fps * steps * p.stride);
      std::unique_ptr<rigid::Solver> trialWorld;
      if (!model.freeBodies.empty())
        trialWorld = freeWorld(model, ctx.previous->tables.at("anchors"), steps*p.stride, p.dt);
      if (yielding) {
        metric = committedMetric;
        updateMetric(nullptr);
        f.step.upload(springs, {edges.data(), edges.size() * sizeof(Edge)});
      }
      if (solidPlastic) {
        hardening = committedHardening;
        dual = committedDual;
        for (size_t i = 0; i < hardening.size(); ++i) model.tets[i].inverse = committedInverse[i];
        updateSolid(nullptr);
      }
      if (crossingBytes || linkCount || guides || solidPlastic || source.growing) {
        if (linkCount) elements[linkSection+5] = steps * p.stride;
        f.step.upload(extension, {elements.data(), elements.size() * sizeof(U)});
      }
      if (chambers) f.step.upload(gas, {history.data(), historyBytes});
      f.step.upload(support, {held.data(), supportBytes});
      f.step.upload(pos, {last.get<float>("local", 3), 12ull * n});
      f.step.upload(velocity, {v.data(), 12ull * n});
      auto refit = [&](U size) {
        // The host streams the heap backwards, children before parents.
        // On device, finish each level before its parents can run.
        if (host)
          dispatch(3, size - 1, 1);
        else {
          U end = size;
          while (end / 2 > width) {
            dispatch(3, end / 2, (end + 1) / 2);
            end = (end + 1) / 2;
          }
          // The remaining levels fit in one workgroup. Pass their
          // exclusive upper bound through laneWidth, as for colours.
          if (end > 1) dispatch(3, end / 2, 1, end);
        }
      };
      bool crossing = false;
      // On an ordinary schedule a local launch can collapse the
      // hierarchy before the exit readback. Reject unrepresentable
      // travel before retrying an increasingly dense contact walk.
      auto checkStrain = [&](U status) {
        if ((status & 16) && !(status & 1))
          throw Error("deformable.steps", "Membrane strain exceeds the yarn limit at " +
                      std::to_string(steps * p.stride) + " substeps.",
                      "Reduce deformation per frame or increase the sampling rate.");
      };
      auto checkMotion = [&](const Vec3 *sample) {
        for (U i = 0; i < n; ++i)
          for (float component : sample[i])
            if (!std::isfinite(component))
              throw Error("deformable.steps", "Cloth motion became unstable.",
                          "Slow the motion here or reduce collision distances where layers are squeezed.",
                          "velocity");
        // Ordinary sweeps can group material steps. A short impact
        // can still fit the material clock even when it outruns the
        // predictor. Reject travel beyond a whole yarn at the finest
        // spacing of this schedule, including on an ordinary trial.
        motionSteps(sample, scheduleLimit);
      };
      // Flushing an ordinary host stream discards the walk certificates
      // and changes the order of nearby contact evaluation. Inspect the
      // same completed sweeps directly in the executor instead.
      constexpr U pollInterval = 16;
      bool watchMotion = boundMotion && model.maxSteps > materialLimit;
      if (host && watchMotion && steps <= materialLimit) {
        hostPoll = [&, elapsed = 0u](const float *speed, U status) mutable {
          if (elapsed && elapsed % (pollInterval * p.stride) == 0) {
            checkStrain(status);
            if (!status) checkMotion(reinterpret_cast<const Vec3 *>(speed));
          }
          ++elapsed;
        };
        watchMotion = false;
      } else hostPoll = {};
      const bool pollWalk = !trialWorld && !host && contacts && rounds < maxRounds;
      for (U s = 1; s <= steps * p.stride; s++) {
        // Check the last completed sweep before starting the next one,
        // including for cloth coupled to free bodies. The final sweep
        // shares the frame readback. Avoid measuring partial manifolds.
        if ((watchMotion || pollWalk) && s > 1 && (s-1) % (pollInterval * p.stride) == 0) {
          flushHost();
          auto saved = f.storage.size();
          auto flag = visits.pages[0];
          flag.bytes = sizeof(U);
          auto status = f.read<U>(flag);
          auto sample = watchMotion ? f.read<Vec3>(velocity.pages[0]) : nullptr;
          f.run();
          // Never measure a partial manifold or a rejected squeeze.
          bool failed = steps > materialLimit ? *status != 0 : (*status & (1 | 16)) != 0;
          if (sample && !*status) checkMotion(sample);
          f.storage.resize(saved);
          if (failed) break;
        }
        // Return-map the previous resolved position, after any contact.
        // The final sample shares the frame readback below.
        if (s > 1 && (yielding || solidPlastic)) {
          flushHost();
          auto page = pos.pages[0];
          page.bytes = 12ull*n;
          auto flag = visits.pages[0];
          flag.bytes = sizeof(U);
          auto data = f.read<float>(page);
          auto failed = f.read<U>(flag);
          f.run();
          bool retry = *failed != 0;
          if (!retry && yielding) {
            updateMetric(data);
            f.step.upload(springs, {edges.data(), edges.size()*sizeof(Edge)});
          }
          if (!retry && solidPlastic && updateSolid(data)) {
            // Leave link counters, reactions and break state on device.
            auto cells = extension;
            cells.pages[0].offset += sizeof(U)*elements[0];
            cells.pages[0].bytes = sizeof(U)*(elements.size()-elements[0]);
            f.step.upload(cells, {elements.data()+elements[0], cells.pages[0].bytes});
          }
          f.storage.resize(f.storage.size()-2);
          if (retry) break;
        }
        ++attempted;
        p.first = (s - 1) % p.stride == 0;
        p.begin = float(s - 1) / (steps * p.stride);
        p.frac = float(s) / (steps * p.stride);
        p.elapsed = (ctx.previous->tick.k + p.frac) / fps;
        if (p.fields) {
          // Global turbulence samples absolute coordinates. Borrow the
          // correction scratch before prediction for the world query.
          dispatch(17, n);
          world::evaluate(f.step, records, payload, p.fields,
                          {receivers, fieldPoints, velocity, hostSamples}, n, loads, world::Receiver::deformable);
        }
        if (chambers) {
          dispatch(14, blocks);
          dispatch(15, chambers);
        }
        if (balls) {
          dispatch(18, balls);
          refit(balls);
          dispatch(50, balls);
          dispatch(19, balls);
        }
        dispatch(0, n);
        dispatch(1, n);
        U base = 0;
        for (size_t i = 0; i < edgeCounts.size(); ++i) {
          U count = edgeCounts[i];
          dispatch(2, count, base, colourOffsets[i]);
          base += count;
        }
        base = 0;
        for (U count : tetCounts) {
          dispatch(20, count, base);
          base += count;
        }
        base = starBase;
        for (U count : starCounts) {
          dispatch(23, count, base);
          base += count;
        }
        if (guides) dispatch(30, guides);
        if (independent) dispatch(40, independent);
        if (coupled) {
          // A release changes both the predictor and the mass split.
          // Retry the whole connected solve before committing positions.
          // Each retry permanently removes at least one row.
          for (;;) {
            dispatch(42, junctions);
            dispatch(43, coupled, independent);
            dispatch(44, junctions);
            if (!breakable) break;
            flushHost();
            auto flagPage = extension.pages[0];
            flagPage.offset += sizeof(U)*(linkSection+10);
            flagPage.bytes = sizeof(U);
            auto changed = f.read<U>(flagPage);
            f.run();
            bool retry = *changed != 0;
            f.storage.pop_back();
            if (!retry) break;
          }
          dispatch(45, junctions);
        }
        auto certify = [&] {
          if (unresolved > 0) dispatch(24, U(edges.size()));
        };
        auto resolve = [&] {
          if (!contacts || s % p.stride) {
            if (graphSize) dispatch(s == 1 ? 57 : 59, n);
            dispatch(12, n);
            if (guides) dispatch(31, guides);
            if (pinnedSolid) {
              if (s % p.stride == 0) dispatch(22, U(model.tets.size()));
            } else if (!model.tets.empty()) dispatch(21, U(model.tets.size()));
            return;
          }
          // The contact query spans a chord from the previous sweep to the
          // free endpoint. This can differ from the accepted elastic motion.
          if (!model.tets.empty()) dispatch(22, U(model.tets.size()));
          dispatch(4, m);
          firstSearch = false;
          refit(m);
          dispatch(9, p.wallCount);
          if (trackSupport) dispatch(60, n);
          dispatch(10, m);
          if (!pureRods) dispatch(56, m);
          if (graphSize) {
            dispatch(57, n);
            dispatch(58, n);
            dispatch(59, n);
          }
          dispatch(5, n);
          if (trackSupport) {
            dispatch(61, n);
            // Intermediate steps of a coarse sweep need the original rows.
            if (selfContact && graphSize && p.stride == 1) {
              dispatch(57, n);
              dispatch(62, n);
              dispatch(63, n);
              dispatch(64, n);
            }
          }

          if (bodies) {
            dispatch(8, m);
            f.service->points(f.step, p.frac, pos, samples, c);
          }
          dispatch(7, n);
          if (bodies) {
            f.service->points(f.step, p.frac, pos, n, c);
            dispatch(11, n);
          }
          if (guides) dispatch(31, guides);
          if (!pinnedSolid && !model.tets.empty()) dispatch(21, U(model.tets.size()));
        };
        if (!trialWorld) {
          if (stitched) dispatch(13, n);
          resolve();
          certify();
          continue;
        }
        auto saved = f.storage.size();
        trialWorld->step(0, s-1, {}, (s-1)*p.dt, [&](rigid::Solver &world) {
          if (!model.anchors.empty()) {
            // Synchronize only the live anchor and its reaction. A later
            // row sees all earlier impulses on the same body.
            View scratch = extension;
            auto &page = scratch.pages[0];
            page.offset += sizeof(U)*elements[linkSection+7];
            page.bytes = 6*sizeof(Vec3);
            for (auto &a : model.anchors) {
              if (a.surface) {
                // The local shape is immutable across retries and checkpoint restarts.
                a.local = world.surface(a.body, a.local, a.rayEnd);
                a.surface = false;
              }
              if (links[a.row].cause) continue;
              auto at = world.anchor(a.body, a.local, model.origin);
              auto previous = at.position;
              auto centre = world.anchor(a.body, world.local_center(a.body), model.origin);
              // Jolt damps both gravity and the reaction before integration.
              // Separate the centre and spin terms because their rates differ.
              auto &spec = model.freeBodies[a.body];
              float linear = std::pow(1-spec.linearDrag, p.dt);
              float angular = std::pow(1-spec.angularDrag, p.dt);
              float translation = linear*centre.mobility[0][0];
              double trace = 0, squares = 0;
              for (U k = 0; k < 3; ++k) {
                float spin = at.velocity[k]-centre.velocity[k];
                at.position[k] += p.dt*(linear*(centre.velocity[k]+p.dt*model.gravity[k])+angular*spin);
                at.mobility[k][k] -= centre.mobility[k][k];
                for (float &value : at.mobility[k]) {
                  value *= angular;
                  squares += double(value)*value;
                }
                trace += at.mobility[k][k];
                at.mobility[k][k] += translation;
              }
              if (s == 1) {
                // Rotation has a null direction along the lever. Recover
                // the larger of the two remaining eigenvalues from their
                // sum and sum of squares, independent of orientation.
                double peak = .5*(trace+std::sqrt(std::max(0., 2*squares-trace*trace)));
                if (!(translation > 0 && peak <= 8192.0*translation))
                  throw Error("constraint.anchor", "Rigid offset exceeds mobility precision.",
                              "Move the anchor closer to the body centre or increase its dimensions.");
              }
              if (!model.joints.empty()) {
                world.project_joints(a.body, a.local, at);
                for (U k = 0; k < 3; ++k)
                  at.position[k] = previous[k] + p.dt*at.velocity[k];
              }
              Vec3 record[] = {at.position, at.mobility[0], at.mobility[1], at.mobility[2], {}, previous};
              f.step.upload(scratch, {record, sizeof(record)});
              dispatch(41, 1, a.row);
              flushHost();
              auto impulse = page;
              impulse.offset += 4*sizeof(Vec3);
              impulse.bytes = 4*sizeof(float);
              auto result = f.read<float>(impulse);
              f.run();
              if (result[3] != 0)
                throw Error("constraint.anchor", "The attachment has insufficient mobility.",
                            "Use finite stiffness or remove a conflicting pin or joint.");
              world.react(a.body, a.local, {result[0], result[1], result[2]});
              f.storage.pop_back();
            }
          }
          // Apply the rigid impulse to the predictor before the shared
          // swept walk, so self contact, walls, rod and volume checks all
          // see its displacement. Passes 5 and 12 add elastic velocity.
          if (stitched) dispatch(13, n);
          flushHost();
          auto old = bindings[2], end = pos.pages[0];
          if (p.stride > 1) old.offset += 12ull*n;
          auto correction = fieldPoints.pages[0];
          old.bytes = end.bytes = correction.bytes = 12ull*n;
          skin.start = f.read<Vec3>(old);
          auto positions = f.read<Vec3>(end);
          auto velocities = f.read<Vec3>(velocity.pages[0]);
          auto shifts = f.read<Vec3>(correction);
          f.run();
          std::copy_n(positions,n,projected.data());
          for (U j = 0; j < n; ++j)
            for (U k = 0; k < 3; ++k)
              speeds[j][k] = velocities[j][k]+shifts[j][k]/p.dt;
          skin.position = projected.data();
          skin.velocity = speeds.data();
          world.couple(skin);
          for (U j = 0; j < n; ++j)
            for (U k = 0; k < 3; ++k) {
              float dv = speeds[j][k]-(velocities[j][k]+shifts[j][k]/p.dt);
              speeds[j][k] = velocities[j][k]+dv;
            }
          f.step.upload(pos,{projected.data(),12ull*n});
          f.step.upload(velocity,{speeds.data(),12ull*n});
          resolve();
          certify();
          flushHost();
          skin.position = f.read<Vec3>(end);
          f.run();
        });
        crossing = !trialWorld->separated(skin);
        f.storage.resize(saved);
        if (crossing) break;
      }
      // Also validate the final projected shell. Pass 15's history is
      // needed for the next step, so only check the volume here.
      if (chambers) {
        dispatch(14, blocks);
        dispatch(16, chambers);
      }
      flushHost();
      auto page = pos.pages[0];
      page.bytes = 12ull * n;
      auto data = f.read<float>(page);
      const U *trial = nullptr;
      if (linkCount) {
        auto rows = extension.pages[0];
        rows.offset += sizeof(U) * elements[linkSection+1];
        rows.bytes = linkBytes;
        trial = f.read<U>(rows);
      }
      const U *nextAcquired = nullptr;
      if (crossingBytes) {
        auto bits = extension.pages[0];
        bits.offset += acquired * sizeof(U);
        bits.bytes = crossingBytes;
        nextAcquired = f.read<U>(bits);
      }
      const U *nextElements = nullptr;
      if (guides) {
        auto rods = extension.pages[0];
        rods.offset += sizeof(U)*elements[1];
        rods.bytes = rodBytes;
        nextElements = f.read<U>(rods);
      }
      auto nextGas = chambers ? f.read<float>(gas.pages[0]) : nullptr;
      auto nextSupport = f.read<float>(support.pages[0]);
      auto speed = f.read<float>(velocity.pages[0]);
      auto flag = visits.pages[0];
      flag.bytes = sizeof(U);
      auto overflow = f.read<U>(flag);
      f.run();
      // An incomplete walk can leave a partial manifold and fail the
      // rigid certificate. Complete that walk at the same clock first.
      if (crossing || *overflow) {
        checkStrain(*overflow);
        if (*overflow & 1) {
          CHECK(rounds < maxRounds);
          rounds = std::min(maxRounds, 2 * rounds);
        } else if (crossing) {
          U elapsed = steps * p.stride;
          if (elapsed >= model.maxSteps)
            throw Error("collision.rigid", "Cannot separate the deformable from a rigid surface.",
                        "Separate initial geometry, reduce travel or increase the sample rate.");
          steps = finer(elapsed);
        } else if (pinnedSolid && (*overflow & 8) && p.stride > 1) {
          // Retry a failed whole chord at the existing link samples.
          steps *= p.stride;
        } else {
          U elapsed = steps * p.stride;
          if ((*overflow & 4) && elapsed >= model.maxSteps)
            throw core::Error("hair.stretch", "Strand collapse or excessive extension after projection.",
                              "Reduce root travel, resolve conflicting contacts or increase sample rate.");
          if ((*overflow & 8) && elapsed >= model.maxSteps)
            throw core::Error("softbody.inversion", "Cannot certify positive solid volume through the step.",
                              "Lower the impact speed or raise Young's modulus to reduce compression."
                              " Increase Max Step for finer time sampling.");
          if ((*overflow & 32) && elapsed >= model.maxSteps)
            throw core::Error("cloth.contact", "Cannot resolve opposing contacts within the step budget.",
                              "Reduce relative speed or increase the sampling rate.");
          if (elapsed >= model.maxSteps)
            throw core::Error("cloth.chamber", "Pressure chamber inverted.",
                              "Reduce compression or time scale.");
          steps = finer(elapsed);
          if (pinnedSolid && elapsed == 1)
            steps = std::max(steps, model.baseSteps);
        }
        f.storage.resize(inputs);
        continue;
      }
      for (U i = 0; i < 3 * n; i++)
        CHECK(std::isfinite(data[i]) && std::isfinite(speed[i]));
      // The sweep count came from the committed velocities. A hard hit on
      // a sealed shell can end the frame moving far faster, after contact
      // and membrane rows have fought over steps too long for either. When
      // the result needs more sweeps than the trial took material steps,
      // it never resolved its own motion. Replay it at the finer clock.
      if (chambers) {
        auto *rate = reinterpret_cast<const Vec3 *>(speed);
        float travel = 0;
        for (const auto &e : edges)
          if (e.c == UINT32_MAX && (nodes[e.a].chamber || nodes[e.b].chamber))
            travel = std::max(travel, length(sub(rate[e.a], rate[e.b])) /
                                      (.15f * length(sub(nodes[e.a].rest, nodes[e.b].rest))));
        U elapsed = steps * p.stride;
        if (elapsed < materialLimit && !(travel / fps <= elapsed)) {
          steps = baseSteps = U(std::min(float(materialLimit),
                                         std::max(2.f * elapsed, std::ceil(travel / fps))));
          f.storage.resize(inputs);
          continue;
        }
      }
      U forecast = 0;
      if (!compression.rows.empty()) {
        U elapsed = steps * p.stride;
        forecast = compression.forecast(last.get<float>("local", 3), data,
                                         ctx.previous->tick.k / fps, p.dt, elapsed, materialLimit, !refinement);
        // Replay the onset once. During a sustained squeeze advance the
        // clock once per tick, without compounding retries on one pose.
        if (!refinement && forecast > elapsed) {
          steps = refinement = forecast;
          f.storage.resize(inputs);
          continue;
        }
        // An independent refinement (e.g. a collision retry) must not
        // become persistent just because the clock was already active.
        if (forecast <= elapsed) forecast = std::min(forecast, refinement);
        if (forecast <= baseSteps) forecast = 0;
      }
      if (linkCount) {
        std::memcpy(links.data(), trial, linkBytes);
        for (auto &r : links) CHECK(std::isfinite(r.load) && std::isfinite(r.extension));
        publishLinks();
      }
      // Check with this trial's breaks and boundary releases. Restore
      // the packed start state on replay, before advancing other history.
      U retry = 0;
      if (movingPins) {
        try {
          clearance::check(model, order, sweepStart, data);
        } catch (const core::Error &error) {
          if (error.code != "cloth.contact" || steps >= model.maxSteps) throw;
          retry = finer(steps * p.stride);
          if (!fitsTrial(retry)) throw; // Keep the offending face and vertex IDs.
        }
      }
      // A finer solve can reveal a later impact. The number of
      // refinements is not a speed measurement. Each replay must
      // strictly increase the rate, fit the cumulative work budget
      // and clear the same travel bound, including the final sweep.
      if (!retry && boundMotion && model.maxSteps > materialLimit) {
        bool fine = steps > materialLimit;
        U required = motionSteps(reinterpret_cast<const Vec3 *>(speed), scheduleLimit);
        if (fine && required > steps) {
          retry = required;
        }
      }
      if (retry) {
        if (linkCount)
          std::memcpy(links.data(), elements.data() + elements[linkSection+1], linkBytes);
        steps = retry;
        f.storage.resize(inputs);
        continue;
      }
      for (size_t i = 0; i < open.size(); ++i)
        elements[acquired+i] = nextAcquired[i] == 1;
      compression.next = forecast;
      if (guides) std::memcpy(elements.data()+elements[1], nextElements, rodBytes);
      if (chambers) std::memcpy(history.data(), nextGas, historyBytes);
      std::memcpy(held.data(), nextSupport, supportBytes);
      if (yielding) {
        updateMetric(data);
        committedMetric.swap(metric);
      }
      if (solidPlastic) {
        updateSolid(data);
        committedHardening.swap(hardening);
        committedDual.swap(dual);
        for (size_t i = 0; i < hardening.size(); ++i) committedInverse[i] = model.tets[i].inverse;
      }
      if (trialWorld) publishBodies(model, ctx.next.tables.at("anchors"), trialWorld.get());
      publish(data);
      if (contacts && !source.growing && !guides) {
        // Inspect only committed endpoints in the actual output space.
        // Reuse the topology and weld exclusions of the initial check.
        auto *world = state.get<float>("P", 3);
        sweepStart.resize(n);
        std::memcpy(sweepStart.data(), world, 12ull*n);
        bool cut = false;
        clearance::check(model, order, sweepStart, nullptr, 0, nullptr, false, &cut);
        if (cut) ctx.next.warnings.push_back(overlapNote(U(ctx.next.tick.k)));
      }
      std::memcpy(state.data(1), speed, 12ull * n);
      if (source.growing) {
        fracture.advance(model, state.get<float>("P",3), state.get<float>("local",3),
                         state.get<float>("v",3), held);
        p.slack = 0;
      }
      f.storage.resize(persistent);
      break;
    }
  };
  auto rate = int64_t(std::round(fps * 1000000.0));

  auto g = std::gcd(rate, int64_t(1000000));
  Rational dt(std::to_string(1000000 / g) +
              (rate == g ? "" : "/" + std::to_string(rate / g)));
  Intent intent{Up::Z,
                {},
                Clock({}, frames > 1 ? std::vector<Span>{{frames - 1, dt}}
                                     : std::vector<Span>{}),
                {0, 0, -9.81f},
                0,
                1,
                1};
  // A prepared take directory supplies the host's exact rational clock
  // and initial topology. Blender consumes the same generations as raw XYZ.
  const bool take = std::filesystem::is_directory(raw);
  vsim::Directory output{raw};
  vsim::Catalog catalog;
  if (take) {
    CHECK(folder.empty());
    auto text = [&](const char *name) {
      std::ifstream file(raw / name, std::ios::binary);
      CHECK(file);
      return std::string(std::istreambuf_iterator<char>(file), {});
    };
    auto manifest = vsim::resolved_manifest(text("manifest.json"), PHYSIKA_BUILD);
    auto scene = vsim::load(manifest, text("scene.json"),
                            [&](auto &b, void *dst) { output.read(b, dst); },
                            UINT64_MAX, &catalog);
    if (published >= 0) catalog = vsim::prefix(raw, published);
    intent.clock = scene.clock;
    std::ofstream resolved(raw / "manifest.json", std::ios::binary);
    resolved << manifest;
    resolved.close();
    CHECK(resolved);
  }
  intent.initial_key = key;
  WorldInfo info{threads, 0, 0, 0, 0};
  info.device = gpu;
  World world(info);
  std::vector<std::unique_ptr<Module>> modules;
  modules.push_back(std::move(module));
  world.load(std::move(intent), {}, std::move(modules));
  vsim::Directory dir{folder};
  if (!checkpoint.empty()) {
    world.restore(checkpoint, [&](auto &b, void *dst) { dir.read(b, dst); });
  }
  if (target == UINT32_MAX)
    target = frames - 1;
  CHECK(target < frames && saved >= -1 && saved <= int64_t(target));
  const size_t row = 12ull * n;
  auto extend = [&](Hash previous, const void *points) {
    std::array<Hash, 2> keys{previous, hash({points, row})};
    return hash({keys.data(), sizeof(keys)});
  };
  // Only published frames survive cancellation. Verify the prefix before
  // truncating any bytes left behind by a later incomplete interval.
  if (saved >= 0) {
    std::ifstream before(raw, std::ios::binary);
    std::vector<Vec3> points(n);
    Hash actual{};
    for (int64_t i = 0; i <= saved; i++) {
      CHECK(before.read(reinterpret_cast<char *>(points.data()), row));
      actual = extend(actual, points.data());
    }
    CHECK(actual == prefix);
    before.close();
    std::filesystem::resize_file(raw, (saved + 1) * row);
  }
  std::ofstream out;
  if (!take)
    out.open(raw, std::ios::binary |
                  (saved < 0 ? std::ios::trunc : std::ios::app));
  CHECK(out);
  auto warn = [&](U tick) {
    if (source.progress) std::cout << "CLOTH_WARNING " << tick << "\n";
    else std::cerr << "WARNING " << overlapNote(tick) << "\n";
  };
  for (U tick : overlaps) warn(tick);
  auto confirm = [&] {
    if (source.progress && !take && saved >= 0)
      std::cout << "CLOTH_SAVED " << saved << std::endl;
  };
  confirm();
  Callbacks callbacks;
  callbacks.sample = [&](const Generation &frame) {
    if (take) {
      if (frame.tick.k <= published) return true;
      auto sample = vsim::index(frame, catalog, [&](auto &b, auto data) {
        output.write(b, data);
      });
      output.publish(frame.tick.k, sample.json, sample.pack_bytes);
      published = saved = frame.tick.k;
      return true;
    }
    auto data = frame.tables.at("cloth").data(0);
    if (!source.growing) out.write(static_cast<const char *>(data), row);
    if (source.progress) out.flush();
    CHECK(out);
    if (!folder.empty())
      prefix = extend(prefix, data);
    saved = frame.tick.k;
    if (!frame.warnings.empty()) {
      overlaps.push_back(U(saved));
      warn(U(saved));
    }
    confirm();
    return true;
  };
  while (saved < int64_t(target)) {
    auto stop = folder.empty() ? target : std::min<int64_t>(target, saved + 24);
    try {
      CHECK(world.advance(stop, callbacks));
    } catch (const Error &e) {
      if (source.progress) throw;
      throw Error(e.code, "Frame " + std::to_string(saved + 2) + ". " + e.what(),
                  e.fix, e.path, e.target, e.bytes);
    }
    if (folder.empty())
      break;
    out.flush();
    CHECK(out);
    std::string pack;
    auto json = world.save([&](auto &b, const void *data) {
      dir.write(b, data);
      pack = b.pack;
    });
    auto path = folder / "packs" / (pack + ".pack");
    auto tmp = path;
    tmp += ".tmp";
    std::filesystem::rename(tmp, path);
    std::ofstream file(folder / "checkpoint.tmp");
    if (compare) {
      CHECK(!json.empty() && json.front() == '{');
      json.insert(1, host ? "\"cloth_host\":1," : "\"cloth_host\":0,");
    }
    file << json;
    file.close();
    CHECK(file);
    std::filesystem::rename(folder / "checkpoint.tmp", index);
  }
  if (!take && linkCount && !folder.empty()) {
    // Recreate from committed state even when restoring at the final tick.
    std::ofstream events(folder / "constraints.txt");
    events.precision(9);
    std::vector<U> order;
    for (U i = 0; i < linkCount; ++i)
      if (links[i].cause) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](U a, U b) {
      return std::tie(links[a].tick, links[a].fraction) < std::tie(links[b].tick, links[b].fraction);
    });
    for (U i : order) {
      auto &r = links[i];
      events << i << ' ' << r.cause << ' ' << r.tick << ' ' << r.step << ' '
               << r.steps << ' ' << r.load << ' ' << r.extension << '\n';
    }
    events.close();
    CHECK(events);
  }
  if (!take)
    out.close();
  CHECK(out);
  return device.limits().device;
}

void warm(gpu::Device &device, Preparation plan) {
  // Before a scene is loaded either response may be needed.
  const bool contacts = plan == Preparation::contact || plan == Preparation::idle;
  auto kernels = sheetKernels(contacts, false);
  if (contacts) kernels.push_back(kernel(5, true));
  device.warm_group(kernels);
}
} // namespace physika::deformable
