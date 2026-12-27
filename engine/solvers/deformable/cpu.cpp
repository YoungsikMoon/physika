// SPDX-License-Identifier: MIT OR Apache-2.0
#include "cloth_solve.cpp"
#include "gpu/device.h"
#include "solve.h"
#include <bitset>
#include <array>
#include <atomic>
#include <algorithm>
#include <condition_variable>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <mutex>
#include <stdexcept>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {
namespace gpu = physika::gpu;
using U = uint32_t;

struct Storage final : gpu::Buffer {
  explicit Storage(size_t size) : data(size) {}
  std::vector<char> data;
  gpu::Page view() const override {
    return {reinterpret_cast<uintptr_t>(data.data()), 0, data.size()};
  }
  void *mapped() override { return data.data(); }
};

char *address(gpu::Page page) {
  return reinterpret_cast<char *>(page.buffer) + page.offset;
}

// The dispatch schedule splits independent ranges into worker groups.
// Finish every group before the next pass consumes its output.
class Host final : public gpu::Device, public gpu::Executor {
  gpu::Limits caps{1ull << 30,  16,       1ull << 30,  31,  {65535, 1, 1}, true,
                   "Slang CPU", "native", "cloth-cpp", true};
  std::mutex mutex;
  std::condition_variable start;
  std::vector<std::thread> workers;
  GlobalParams_0 *job = nullptr;
  alignas(128) std::atomic<U> remaining{0};
  alignas(128) std::atomic<U> pending{0};
  bool stop = false;

  static void pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
  void walk() {
    ComputeVaryingInput range{};
    U count = 0;
    U left = remaining.load(std::memory_order_relaxed);
    while (left) {
      // A successful claim pins the current job through completion.
      // A late claimant may join a later job with the same group count.
      if (!remaining.compare_exchange_weak(left, left - 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) continue;
      range.startGroupID.x = --left;
      cloth_solve_Group(&range, nullptr, job);
      ++count;
    }
    if (count) pending.fetch_sub(count, std::memory_order_release);
  }
  void worker() {
    for (;;) {
      // Adjacent colours arrive microseconds apart. Keep helpers ready
      // across the barrier, then park during longer serial work.
      auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(150);
      for (U i = 1; !remaining.load(std::memory_order_relaxed); ++i) {
        if (i % 256 == 0 && std::chrono::steady_clock::now() >= until) break;
        pause();
      }
      if (!remaining.load(std::memory_order_relaxed)) {
        std::unique_lock lock(mutex);
        start.wait(lock, [&] { return stop || remaining.load(std::memory_order_relaxed); });
        if (stop) return;
      }
      walk();
    }
  }
  void finish() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    start.notify_all();
    for (auto &t : workers)
      t.join();
  }
  const std::vector<physika::core::Vec3> &clearancePose;
  const std::function<void(const float *, uint32_t)> &poll;
  // Each side can close the initial gap by its start displacement plus
  // its sweep length. These also bound the relative speed used by
  // conservative advancement. Include the prescribed points.
  bool separated(const GlobalParams_0 &g) const {
    const auto &p = *g.args_0.data;
    if (!(p.slack_0 > 0)) return false;
    float offset = 0, travel = 0;
    for (U i = 0; i < p.vertices_0; ++i) {
      const auto &r = clearancePose[i];
      auto a = g.old_0.data + 3 * i, b = g.pos_0.data + 3 * i;
      auto sq = [](float x) { return x * x; };
      float d = sq(a[0]-r[0]) + sq(a[1]-r[1]) + sq(a[2]-r[2]);
      float t = sq(a[0]-b[0]) + sq(a[1]-b[1]) + sq(a[2]-b[2]);
      if (!(d + t < p.slack_0 * p.slack_0)) return false;
      offset = std::max(offset, d);
      travel = std::max(travel, t);
    }
    return 2 * (std::sqrt(offset) + std::sqrt(travel)) < p.slack_0;
  }
  std::vector<float> reference;
  // Reuse an empty walk only while both ends of every linear segment
  // remain within half the certified surplus. The reference is the
  // free endpoint at rebuild, including prescribed collision meshes.
  bool inside(const GlobalParams_0 &g, float margin) {
    auto a = g.old_0.data, b = g.pos_0.data;
    for (size_t i = 0; i < reference.size(); i += 3) {
      float d = 0, e = 0;
      for (U k = 0; k < 3; ++k) {
        float x = a[i+k] - reference[i+k], y = b[i+k] - reference[i+k];
        d += x*x;
        e += y*y;
      }
      if (!(d < .24f*margin*margin && e < .24f*margin*margin)) return false;
    }
    return true;
  }
  template<class Report>
  bool dispatch(const gpu::Dispatch &d, Report report) {
    if (d.entry != "cloth_solve" || d.bindings.size() != 31)
      throw std::logic_error("Unexpected CPU cloth dispatch");
    GlobalParams_0 g{};
    size_t k = 0;
    auto bind = [&](auto &b) {
      auto p = d.bindings.at(k++);
      b.data = reinterpret_cast<decltype(b.data)>(address(p));
      b.count = p.bytes / sizeof(*b.data);
    };
    bind(g.args_0);
    bind(g.pos_0);
    bind(g.old_0);
    bind(g.vel_0);
    bind(g.weight_0);
    bind(g.edges_0);
    bind(g.faces_0);
    bind(g.offsets_0);
    bind(g.incident_0);
    bind(g.order_0);
    bind(g.tree_0);
    bind(g.correction_0);
    bind(g.dist_0);
    bind(g.normal_0);
    bind(g.wall_0);
    bind(g.pinStart_0);
    bind(g.pinEnd_0);
    bind(g.rest_1);
    bind(g.materials_0);
    bind(g.owner_0);
    bind(g.boundary_0);
    bind(g.poses_0);
    bind(g.sweptWalls_0);
    bind(g.contact_0);
    bind(g.loads_0);
    bind(g.faceBlocks_0);
    bind(g.chambers_0);
    bind(g.partials_0);
    bind(g.gas_0);
    bind(g.visits_0);
    bind(g.elements_0);
    // Each call completes before the next pass consumes its output.
    bool empty = false;
    reference.clear();
    U active = 0;
    // Each frame, retry or restart begins a fresh command stream.
    bool snapshot = false;
    for (U i = 0; i < g.args_0.count; ++i, ++g.args_0.data) {
      // One host dispatch can contain the entire frame. Report between
      // groups of completed passes without splitting the command stream.
      if (i && i % 16 == 0 && !report()) return false;
      const auto &p = *g.args_0.data;
      if (p.passId_0 == 0 && poll) poll(g.vel_0.data, g.visits_0.data[0]);
      if (p.passId_0 == 18) empty = false;
      if (p.passId_0 == 4) empty = separated(g);
      if (empty) {
        if (p.passId_0 == 4 || p.passId_0 == 3 || p.passId_0 == 56) continue;
        if (p.passId_0 == 10) {
          const U rods = g.elements_0.data[1];
          const bool compact = rods && g.elements_0.data[rods+1];
          std::memset(g.contact_0.data, 0, (compact ? 8 : 24) * p.leaves_0 * sizeof(*g.contact_0.data));
          continue;
        }
      }
      if (p.passId_0 == 10) {
        auto query = p;
        if (!reference.empty() && inside(g, p.slack_0)) {
          query.slack_0 = -1;
          // Keep a handful of remaining tree walks on the caller.
          if (active < 32) query.laneWidth_0 = p.count_0;
        } else {
          // Both endpoints were tested in the expanded sweep. Centre
          // the certificate on the later one, nearest the next sweep.
          reference.assign(g.pos_0.data, g.pos_0.data + 3*p.vertices_0);
          // A sweep wider than the reuse interval is unlikely to
          // amortize an enlarged tree walk, as is the last sweep.
          if (p.frac_0 == 1 || !inside(g, p.slack_0)) {
            query.slack_0 = 0;
            reference.clear();
          }
        }
        auto job = g;
        job.args_0.data = &query;
        execute(job);
        if (query.slack_0 > 0) {
          active = 0;
          for (U j = 1; j <= p.leaves_0; ++j)
            if (g.visits_0.data[j] != 1) ++active;
        }
      } else if (p.passId_0 == 56) {
        // Tail words are private to each leaf, separate from cached
        // neighbour lists and the traversal cursors.
        auto flags = g.visits_0.data + g.visits_0.count - p.count_0;
        std::fill_n(flags, p.count_0, 0u);
        execute(g);
        for (U j = 0; j < p.count_0; ++j) g.visits_0.data[0] |= flags[j];
      } else if ((p.passId_0 == 19 || p.passId_0 == 50) && p.slack_0 > 0) {
        // Each point moves less than sqrt(3)/4 of the spherical margin
        // when each component moves less than 1/4. A flat OR reduction
        // vectorizes across the packed xyz stream. Reject NaNs too.
        auto query = p;
        auto saved = g.visits_0.data + 1;
        auto xyz = g.pos_0.data;
        U changed = !snapshot;
        if (snapshot) {
          float limit = .25f*p.slack_0;
          for (U j = 0; j < 3*p.vertices_0; ++j) {
            float prev;
            std::memcpy(&prev, saved+j, sizeof(float));
            changed |= !(std::abs(xyz[j]-prev) < limit);
          }
        }
        if (changed) {
          std::memcpy(saved, xyz, 3*p.vertices_0*sizeof(float));
          snapshot = true;
        } else query.slack_0 = -p.slack_0;
        auto batch = g;
        batch.args_0.data = &query;
        execute(batch);
      } else execute(g);
    }
    return true;
  }
  void execute(GlobalParams_0 &g) {
    const auto &p = *g.args_0.data;
    U count = (p.count_0 + p.laneWidth_0 - 1) / p.laneWidth_0;
    if (!workers.empty() && count > 1) {
      {
        std::lock_guard lock(mutex);
        job = &g;
        pending.store(count, std::memory_order_relaxed);
        remaining.store(count, std::memory_order_release);
      }
      // A short pass can use helpers still polling after the last walk.
      // Let sleeping workers wait for the next substantial batch.
      const U op = p.passId_0;
      if (p.laneWidth_0 >= 256 || (op != 0 && op != 2 && op != 4 && op != 5 && op != 56))
        start.notify_all();
      walk();
      for (U spins = 0; pending.load(std::memory_order_acquire); ++spins) {
        if (spins < 4096) pause();
        else std::this_thread::yield();
      }
      job = nullptr;
    } else {
      ComputeVaryingInput range{};
      range.endGroupID = {count, 1, 1};
      cloth_solve(&range, nullptr, &g);
    }
  }

public:
  Host(U threads, const std::vector<physika::core::Vec3> &pose,
       const std::function<void(const float *, uint32_t)> &observe)
      : clearancePose(pose), poll(observe) {
    try {
      for (U i = 1; i < std::min(threads, 8u); ++i)
        workers.emplace_back([this] { worker(); });
    } catch (...) {
      finish();
      throw;
    }
  }
  ~Host() override { finish(); }
  const gpu::Limits &limits() const override { return caps; }
  gpu::Cost overhead() const override { return {}; }
  gpu::Cost cost(gpu::Allocation a) const override { return {a.bytes, 0}; }
  std::unique_ptr<gpu::Buffer> allocate(gpu::Allocation a) override {
    return std::make_unique<Storage>(a.bytes);
  }
  uint32_t group_width(const std::string &) const override { return 1; }
  void warm_group(const std::vector<gpu::Kernel> &) override {}
  void *timeline() const override { return nullptr; }
  gpu::Value completed() const override { return 0; }
  void wait(gpu::Value) override {}
  void wait_host(gpu::Value) override {}
  gpu::Executor &executor() override { return *this; }
  std::vector<gpu::Timing> collect() override { return {}; }
  gpu::Receipt
  run(const gpu::Chunks &chunks, gpu::Value, gpu::Value,
      const std::function<bool(gpu::Progress)> &progress) override {
    gpu::Receipt receipt{};
    for (auto &chunk : chunks) {
      for (auto &cmd : chunk.commands) {
        if (auto c = std::get_if<gpu::Copy>(&cmd))
          std::memcpy(address(c->dst), address(c->src), c->src.bytes);
        else if (auto d = std::get_if<gpu::Dispatch>(&cmd)) {
          if (!dispatch(*d, [&] {
                return !progress || progress({receipt.submitted, chunks.size(), 0});
              })) {
            receipt.cancelled = true;
            return receipt;
          }
        }
      }
      ++receipt.submitted;
      if (progress && !progress({receipt.submitted, chunks.size(), 0})) {
        receipt.cancelled = true;
        break;
      }
    }
    return receipt;
  }
};
} // namespace

std::shared_ptr<physika::gpu::Device>
deformable_cpu(uint32_t threads,
               const std::vector<physika::core::Vec3> &clearancePose,
               const std::function<void(const float *, uint32_t)> &poll) {
  return std::make_shared<Host>(threads, clearancePose, poll);
}
