// SPDX-License-Identifier: MIT OR Apache-2.0
#include "capi/cli.h"
#include "solvers/cloth/solve.h"
#include "solvers/deformable/prepare.h"
#include "solvers/liquid/module.h"
#ifdef __APPLE__
#include <IOKit/ps/IOPowerSources.h>
#include <IOKit/ps/IOPSKeys.h>
#include <dlfcn.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#undef nil
#endif
#include "export/sequence.h"
#include "core/vsim/input.h"
#include <algorithm>
#include <atomic>
#include <bitset>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <csignal>
#include <condition_variable>
#include <future>
#include <mutex>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <thread>
#ifdef _WIN32
#include "capi/windows_output.h"
#include <psapi.h>
#include <io.h>
#include <fcntl.h>
#else
#include <poll.h>
#include <unistd.h>
#include <sys/resource.h>
#endif
#include "core/writer_lock.h"
#ifdef __linux__
#include <cerrno>
#include <sched.h>
#endif
#ifdef PHYSIKA_TEST_FAULT
#include "tests/fault.h"
#endif

namespace physika::fracture { int cut(); int surface(); }
namespace fs = std::filesystem;
using Path = fs::path;
namespace physika::particles { int solve(const Path &, const Path &, int, bool); }
using namespace physika;
using namespace physika::core;
using namespace physika::cli;
using Timer = std::chrono::steady_clock;
static_assert(std::atomic<bool>::is_always_lock_free);
static std::ostream *diagnostic_stream = &std::cerr;
static std::atomic<bool> cancelled{false};

#ifndef _WIN32
// Poll at each buffer refill, including in the middle of a float. A bounded
// wait also observes signals delivered to another thread before poll starts.
// This is the sole reader of the host pipe, including the live export path.
class HostBuffer : public std::streambuf {
  char bytes[8192];
  int timeout;
 public:
  explicit HostBuffer(bool worker) : timeout(worker ? -1 : 50) {}
 private:
  int_type underflow() override {
    pollfd input{STDIN_FILENO, POLLIN, 0};
    while (!cancelled) {
      int ready = poll(&input, 1, timeout);
      if (!ready) continue;
      if (ready < 0 || cancelled) break;
      auto count = ::read(input.fd, bytes, sizeof bytes);
      if (count <= 0) break;
      setg(bytes, bytes, bytes + count);
      return traits_type::to_int_type(*gptr());
    }
    return traits_type::eof();
  }
};
#endif

static uint64_t peak_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS memory{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof memory)) return memory.PeakWorkingSetSize;
#else
  rusage usage{};
  if (!getrusage(RUSAGE_SELF, &usage)) {
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return uint64_t(usage.ru_maxrss) * 1024;
#endif
  }
#endif
  return 0;
}

static std::string read_text(const Path &path) {
  if (!fs::is_regular_file(path)) throw Error("vsim.io", "Missing input", "Provide a complete scene", path.u8string());
  std::ifstream f(path, std::ios::binary);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  std::string text(fs::file_size(path), '\0');
  f.read(text.data(), text.size());
  return text;
}

static void publish_text(const Path &path, const std::string &text) {
  auto tmp = path;
  tmp += ".tmp";
  std::ofstream f(tmp, std::ios::binary);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  f.write(text.data(), text.size());
  f.close();
  fs::rename(tmp, path);
}

// The take belongs to the caller once it can start producing new frames.
// Until then, unwind only paths we created, in reverse creation order.
struct Admission {
  std::vector<Path> owned;
  std::vector<char> buffer = std::vector<char>(block_size);
  ~Admission() {
    std::error_code ignored;
    for (auto i = owned.rbegin(); i != owned.rend(); ++i) fs::remove(*i, ignored);
  }
  void directory(const Path &path) {
    if (!fs::create_directory(path))
      throw Error("cli.exists", "Output already exists", "Choose a fresh take path", path.u8string());
    owned.push_back(path);
  }
  void copy(const Path &from, const Path &to) {
    std::ifstream input(from, std::ios::binary);
    input.exceptions(std::ios::badbit);
    if (!input)
      throw Error("vsim.io", "Cannot open input", "Check the take", from.u8string());
    // Register ownership between exclusive creation and the first write.
    // copy_file can leave a partial destination when the disk fills.
    owned.push_back(to);
#ifdef _WIN32
    auto file = _wfopen(to.c_str(), L"wbx");
#else
    auto file = std::fopen(to.c_str(), "wbx");
#endif
    if (!file) {
      owned.pop_back();
      throw Error("vsim.io", "Cannot create output", "Check the destination", to.u8string());
    }
    std::unique_ptr<std::FILE, decltype(&std::fclose)> dest(file, std::fclose);
    while (input.read(buffer.data(), buffer.size()) || input.gcount()) {
      size_t bytes = size_t(input.gcount());
      if (std::fwrite(buffer.data(), 1, bytes, file) != bytes)
        throw Error("vsim.io", "Cannot write output", "Check disk space", to.u8string());
    }
    if (std::fclose(dest.release()))
      throw Error("vsim.io", "Cannot close output", "Check disk space", to.u8string());
  }
  void publish(const Path &path, const std::string &text) {
    auto tmp = path;
    tmp += ".tmp";
    owned.push_back(std::move(tmp));
    publish_text(path, text);
    owned.back() = path;
  }
  void commit() { std::vector<Path>().swap(owned); }
};

static Block block(const vs_ref &ref) {
  Block b{{}, ref.pack, ref.offset, ref.bytes};
  std::copy_n(ref.hash, b.hash.size(), b.hash.begin());
  return b;
}

// One publication in flight. The next solver step can proceed while the
// filesystem commits the preceding pack and index. The producer joins
// before reusing the output, so failures cannot leave holes in the take.
class Publisher {
  std::mutex mutex;
  std::condition_variable ready;
  std::packaged_task<void()> next;
  bool stopping = false;
  std::thread worker;

  void run() {
    for (;;) {
      std::unique_lock lock(mutex);
      ready.wait(lock, [&] { return stopping || next.valid(); });
      if (!next.valid()) return;
      auto task = std::move(next);
      lock.unlock();
      task();
    }
  }
public:
  std::future<void> submit(std::packaged_task<void()> task) {
    if (!worker.joinable()) worker = std::thread([this] { run(); });
    auto result = task.get_future();
    {
      std::lock_guard lock(mutex);
      next = std::move(task);
    }
    ready.notify_one();
    return result;
  }
  ~Publisher() {
    if (!worker.joinable()) return;
    {
      std::lock_guard lock(mutex);
      stopping = true;
    }
    ready.notify_one();
    worker.join();
  }
};

struct Bake {
  std::istream &host;
  Path source;
  int64_t every = 0, resume = -1;
  vsim::Directory output;
  vdb::Sequence volumes;
  struct PendingTick {
    int64_t tick;
    std::string index;
    uint64_t bytes;
  };
  std::optional<PendingTick> pending;
  std::vector<std::byte> prefix;
  std::future<void> committed;
  Publisher publisher;

  int64_t last = -1, end = -1;
  std::vector<std::string> warnings;
  std::exception_ptr failure;
  bool interrupted_field = false;
  // About what has to be solved again when the graphics stop. Saving takes
  // a twentieth of the time at most, also on a slow disk.
  Timer::duration interval = std::chrono::minutes(1), save_time{};
  int share = 20;
  Timer::time_point saved = Timer::now();
  // Retained liquid takes can also outlive Blender itself.
  bool retained = false;
  bool (*wanted)(const vs_world &) = can_go_on;
  bool rolling = false;
  bool (*sampled)(const vs_world &) = host_sampled;
  // A test gives less room, stops within a frame, lets saving fail, says that a
  // host samples, and counts.
  uintmax_t room = UINTMAX_MAX;
  int (*progressed)(const char *) = [](const char *) { return int(cancelled); };
  decltype(&vs_save) save = vs_save;
  uint64_t unspent = 0;
  size_t saves = 0;

  Bake(std::istream &input, Path source, Path target) : host(input), source(source), output{target} {}

  Path checkpoint_pack(int64_t tick) const {
    return output.path / "packs" / ("checkpoint-" + vsim::pack_name(tick) + ".pack");
  }
  Path checkpoint_index(int64_t tick) const {
    return output.path / "checkpoints" / (vsim::pack_name(tick) + ".json");
  }
  // Between the checkpoints that were asked for and the one at the end, a
  // bake keeps its latest only.
  bool spare(int64_t tick) const {
    return tick >= 0 && tick < end && !(every && tick && tick % every == 0);
  }
  static bool remove(const Path &path) {
    std::error_code ec;
    fs::remove(path, ec);
    return !ec;
  }
  // The latest one there is, of either kind.
  static int64_t newest(const vs_world &w) {
    return checkpoints(w).empty() ? -1 : checkpoints(w).rbegin()->first;
  }
  void retire(vs_world &w, int64_t tick) {
    remove(checkpoint_index(tick));
    retire_checkpoint(w, tick, remove(checkpoint_pack(tick)));
  }
  // Frames come first. The checkpoint that the engine keeps for itself gives way
  // to them, not one that was asked for or that a host's fields need. Nothing
  // else ever costs one before the next is in place.
  void make_room(vs_world &w, uint64_t bytes) {
    const auto tick = newest(w);
    if (!spare(tick) || sampled(w)) return;
    std::error_code ec;
    auto available = fs::space(output.path, ec).available;
    if (bytes > disk_left(w) || (!ec && bytes + 2 * block_size > available)) retire(w, tick);
  }

  static std::string going_on(int64_t tick) {
    return "The graphics stopped. Going on from tick " + std::to_string(tick) + ".";
  }

  void flush_prefix(const std::string &name) {
    if (prefix.empty()) return;
    output.write(Block{{}, name, 0, prefix.size()}, prefix.data());
    prefix.clear();
  }

  // A failed Directory::publish must not look like a sample cancellation.
  template<class F> int attempt(F fn) noexcept {
    try {
      fn();
      return 0;
    } catch (...) {
      failure = std::current_exception();
      return 1;
    }
  }

  static int read(void *ctx, const vs_ref *ref, void *dst) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      auto data = block(*ref);
      if (data.pack == "scene") b.output.read(data, dst);
      else vsim::Directory{b.source}.read(data, dst);
    });
  }

  static int read_output(void *ctx, const vs_ref *ref, void *dst) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] { b.output.read(block(*ref), dst); });
  }

  static int write(void *ctx, const vs_ref *ref, const void *src) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      // The preceding VDB owns the remaining disk allowance during the
      // solver step. Settle it before the next pack starts consuming bytes.
      if (b.pending) {
        b.drain();
        if (ref->bytes > disk_left(*b.volumes.world))
          throw Error("world.disk", "Take exceeds disk budget", "Increase disk budget or reduce tick count");
      }
      // Coalesce the small column writes in the first block. Keep
      // streaming large packs and checkpoints with bounded memory.
      if (b.volumes.grids.empty() && ref->offset == b.prefix.size()
          && ref->bytes < block_size - b.prefix.size()
          && std::string_view(ref->pack).find("checkpoint-") != 0) {
        auto data = static_cast<const std::byte *>(src);
        b.prefix.insert(b.prefix.end(), data, data + ref->bytes);
      } else {
        b.flush_prefix(ref->pack);
        b.output.write(block(*ref), src);
      }
    });
  }

  static int field(void *ctx, const char *request, const float *xyz, size_t n, float *out) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      vsim::Json json(request);
      std::cout << "SAMPLE " << json.root()["tick"].tick() << ' ' << json.root()["index"].count()
                << std::setprecision(9);
      for (size_t i = 0; i < 3*n; ++i) std::cout << ' ' << xyz[i];
      if (!(std::cout << std::endl)) throw Error("cli.pipe", "Cannot send SAMPLE", "Check host connection");
      // A cancelled refill looks like EOF, which can complete a numeric prefix.
      for (size_t i = 0; i < 4*n; ++i)
        if (cancelled || !(b.host >> out[i]) || cancelled || !std::isfinite(out[i])) {
          b.interrupted_field = cancelled;
          throw Error("cli.field", "Invalid host response", "Return four finite values per position");
        }
    });
  }

  void progress(int64_t tick) {
    volumes.unpublished.clear();
    last = tick;
    std::cout << "PROGRESS " << uint64_t(last)+1 << ' ' << uint64_t(end)+1 << std::endl;
  }

  // A visible tick must have all its sidecars. Keep its pack staged while
  // the solver advances, then publish before accepting another snapshot.
  void drain() {
    if (!pending) return;
    auto frame = std::move(*pending);
    pending.reset();
    if (committed.valid()) {
      committed.get();
    } else {
      output.publish(frame.tick, volumes.seal(std::move(frame.index)), frame.bytes);
    }
    progress(frame.tick);
  }

  static int sample(void *ctx, const vs_sample *s) {
    auto &b = *static_cast<Bake *>(ctx);
    if (b.attempt([&] {
      b.drain();
      if (b.volumes.grids.empty()) {
        PendingTick frame{s->tick, s->index_json, s->pack_bytes};
        b.committed = b.publisher.submit(std::packaged_task<void()>([&b, frame = std::move(frame)] {
          b.flush_prefix(vsim::pack_name(frame.tick));
          b.output.publish(frame.tick, frame.index, frame.bytes);
        }));
        b.pending = PendingTick{s->tick, {}, 0};
      } else {
        // The volumes take less than their values, but for the tree.
        uint64_t bytes = block_size;
        for (size_t i = 0; i < s->count; ++i)
          if (b.volumes.grids.count(s->columns[i].table)) bytes += 5ull * s->columns[i].count * s->columns[i].lanes;
        b.make_room(*b.volumes.world, bytes);
        b.volumes.submit(*s);
        b.pending = PendingTick{s->tick, s->index_json, s->pack_bytes};
      }
      for (size_t i = 0; i < s->warning_count; ++i) {
        *diagnostic_stream << "WARNING " << s->warnings[i] << '\n';
        b.warnings.emplace_back(s->warnings[i]);
      }
    })) return 1;
    // Stop at this frame to save a checkpoint.
    return b.rolling && ((b.retained && s->tick == 1) ||
                         Timer::now() - b.saved >= std::max(b.interval, b.share * b.save_time));
  }

  void admit(Admission &setup, vs_world *w, std::string &manifest, std::string &scene) {
    setup.directory(output.path);
    setup.directory(output.path / "packs");
    setup.directory(output.path / "ticks");
    // Verify the retained pack, then stream lazy tracks from those same bytes.
    setup.copy(source / "packs/scene.pack", output.path / "packs/scene.pack");
    // Live export and the retained scene pack can both consume space
    // on this volume. Measure after both are complete, before admission.
    std::error_code ec;
    auto available = fs::space(output.path, ec).available;
    available = std::min(available, room);
    if (!ec && available != uintmax_t(-1)) {
      if (!available) throw Error("world.disk", "No output space available", "Free space on the target volume");
      budget_output(*w, available);
    }
    vs_error error{};
    // Hash the exact schema that resume will read, including derived grids.
    manifest = vsim::resolved_manifest(manifest, PHYSIKA_BUILD);
    if (vs_load(w, manifest.data(), manifest.size(), scene.data(), scene.size(),
                nullptr, 0, read, this, &error) != VS_OK) {
      if (failure) std::rethrow_exception(failure);
      throw std::string(error.json);
    }
    end = last_tick(*w);
    charge_output(*w, scene.size());
    setup.publish(output.path / "scene.json", scene);
    std::string().swap(scene);
    charge_output(*w, manifest.size());
    setup.publish(output.path / "manifest.json", manifest);
  }

  int run(uint32_t threads, bool live, gpu::Session *session = nullptr) {
    const auto start = Timer::now();
    gpu::Session recovery;
    vs_open_info info{};
    info.abi = VS_ABI;
    info.threads = threads;
    vs_error error{};
    std::unique_ptr<vs_world, decltype(&vs_close)> w(vs_open(&info, nullptr, &error), vs_close);
    if (!w) throw std::string(error.json);
    use_session(*w, session);
    // A live exporter names the module up front, then publishes the
    // directory on stdin after closing its scene files.
    if (live) {
      prepare_export(*w, source.string());
      std::string path;
      if (!std::getline(host, path, '\0') || host.eof() || path.empty())
        throw Error("cli.export", "Incomplete scene export", "Check exporter connection");
      source = fs::u8path(path);
    }
    auto manifest = read_text(source / "manifest.json");
    auto scene = read_text(source / "scene.json");
    std::string checkpoint;
    if (resume >= 0) {
      checkpoint = read_text(source / "checkpoints" / (vsim::pack_name(resume) + ".json"));
      if (vsim::Json(checkpoint).root()["tick"].tick() != resume)
        throw Error("cli.resume", "Wrong checkpoint tick", "Select a saved tick");
    }
    auto parsed = Timer::now();
    Admission setup;
    admit(setup, w.get(), manifest, scene);
    volumes.open(*w, output.path, manifest, threads);
    if (!volumes.grids.empty()) {
      setup.directory(volumes.root);
      for (auto &[grid, spec] : volumes.grids) setup.directory(volumes.root / grid);
    }
    std::string().swap(manifest);
    auto built = Timer::now();
    auto heard = [](void *ctx, const char *json) -> int {
#ifdef PHYSIKA_TEST_FAULT
      fault::progress(json);
#endif
      return static_cast<Bake *>(ctx)->progressed(json);
    };
#ifdef PHYSIKA_TEST_FAULT
    fault::install(interval, share);
    save = fault::save;
    fault::begin(output.path);
#endif
    vs_callbacks cb{this, sample, heard, field, read, write};
    int status = VS_OK;
    rolling = (retained || wanted(*w)) && !every; // who asks for some gets those alone: ours could take the room of one
    before_frames(*w, [this, world = w.get()](uint64_t bytes) { make_room(*world, bytes); });
    gpu::Retries retries;
    struct Recovery {
      std::string error;
      int64_t tick, from;
    };
    std::vector<Recovery> recoveries;
    std::string unsaved; // the device's error, if it cost the last checkpoint
    auto warn = [&](std::string text) {
      *diagnostic_stream << "WARNING " << text << std::endl;
      warnings.push_back(std::move(text));
    };
    auto recover = [&] {
      int result = VS_ERROR;
      while (result == VS_ERROR && !failure && error.json &&
             retries.wait(vsim::Json(error.json).root()["code"].str())) {
        const auto checkpointed = newest(*w), from = std::max(checkpointed, resume) + 1;
        recoveries.push_back({error.json, last + 1, from});
        // Blender counts its frames otherwise, and words this by itself.
        std::cout << "RECOVERY " << from << std::endl;
        if (session) warnings.push_back(going_on(from));
        else warn(going_on(from));
#ifdef PHYSIKA_TEST_FAULT
        fault::note("recovery", ",\"tick\":" + std::to_string(last + 1) + ",\"from\":" +
                    std::to_string(recoveries.back().from) + ",\"error\":" + error.json);
#endif
        auto replay = cb;
        std::string index;
        if (checkpointed >= 0 || resume >= 0) {
          if (checkpointed >= 0) replay.read = read_output;
          auto root = checkpointed >= 0 ? output.path : source;
          auto tick = checkpointed >= 0 ? checkpointed : resume;
          index = read_text(root / "checkpoints" / (vsim::pack_name(tick) + ".json"));
        }
        result = cli::replay(*w, threads, session ? session : &recovery,
                             read_text(output.path / "manifest.json"),
                             read_text(output.path / "scene.json"), index, std::max(last, resume),
                             replay, &error);
      }
      return result;
    };
    if (resume >= 0) {
      status = vs_restore(w.get(), checkpoint.data(), checkpoint.size(), read, this, &error);
      std::string().swap(checkpoint);
      if (status == VS_ERROR) status = recover();
      if (status == VS_ERROR) throw std::string(error.json);
      if (status != VS_OK) return status;
      const auto first_warning = warnings.size();
      for (int64_t k = 0; k <= resume; ++k) {
        auto name = vsim::pack_name(k);
        auto pack = Path("packs") / (name + ".pack");
        auto index = Path("ticks") / (name + ".json");
        auto text = read_text(source / index);
        charge_output(*w, fs::file_size(source / pack));
        setup.copy(source / pack, output.path / pack);
        // Restore never samples the saved prefix again. Step limits
        // can issue warnings on any tick, including before the save.
        vsim::Json tick(text);
        tick.root()["warnings"].each([&](vsim::Value warning) { warnings.push_back(warning.str()); });
        if (!volumes.grids.empty()) {
          for (auto &[grid, spec] : volumes.grids) {
            auto frame = Path("vdb") / grid / vdb::Sequence::filename(k);
            charge_output(*w, fs::file_size(source / frame));
            setup.copy(source / frame, output.path / frame);
            if (vdb::Sequence::signature(output.path / frame) != tick.root()["vdb"][grid.c_str()].str())
              throw Error("vdb.damaged", "Damaged volume frame", "Restore the frame or rebake.",
                          (source / frame).u8string());
          }
        }
        // Publish exactly the index that authenticated the copied frames.
        setup.publish(output.path / index, text);
      }
      load_prefix(*w, output.path, resume);
      for (size_t i = first_warning; i < warnings.size(); ++i)
        *diagnostic_stream << "WARNING " << warnings[i] << '\n';
      last = resume;
    }
    setup.commit();
    // The host streams the authenticated prefix through its usual reader.
    if (retained)
      for (int64_t k = 0; k <= resume; ++k) progress(k);
    auto dir = output.path / "checkpoints";
    // A host can interrupt a SAMPLE read in the middle of a solver step.
    // Keep the last committed boundary on disk until that step completes.
    bool initial = true;
    do {
      auto target = every ? std::min(end, (last / every + 1) * every) : end;
      if (initial) target = std::max<int64_t>(0, last);
      else if (host_sampled(*w)) target = last + 1;
      bool replay_cancelled = false;
      do {
        status = vs_advance(w.get(), target, &cb, &error);
        attempt([&] { drain(); });
        // The bake stopped itself to save.
        if (status == VS_CANCELLED && !cancelled && !failure) status = VS_OK;
        if (status != VS_ERROR) break;
        status = recover();
        // Replay can stop before reaching the published boundary. Only
        // ordinary advance cancellation has a checkpointable current tick.
        replay_cancelled = status == VS_CANCELLED;
      } while (status == VS_OK);
      if (replay_cancelled || status == VS_ERROR || failure || last == newest(*w)) break;
      bool starting = initial;
      initial = false;
      // A retained retry must stand alone when Blender removes its source.
      // Save the restored boundary before advancing past that prefix.
      if (starting && last < end && status == VS_OK && !host_sampled(*w) && !(retained && resume >= 0)) continue;
      // A complete worker take needs no further solver state.
      if (last == end && session) {
        if (spare(newest(*w))) retire(*w, newest(*w));
        break;
      }
      if (!between_frames(*w)) {
        const auto tick = newest(*w);
        warn("Stopped within tick " + std::to_string(last + 1) + ", which can't be saved. " +
             (tick < 0 ? "There is no checkpoint to resume from." : "Resume from tick " + std::to_string(tick) + "."));
        break;
      }
      // No checkpoint is worth a frame. If it can't be had, for whatever
      // reason, the bake goes on without it.
      const bool needed = status == VS_CANCELLED || !spare(last);
      const Path pack = checkpoint_pack(last), staged = Path(pack).concat(".tmp"), row = checkpoint_index(last);
      std::string problem;
      auto began = Timer::now();
      for (;;) {
        const char *index = nullptr;
        const auto before = newest(*w);
        bool placed = false;
        try {
          if (save(w.get(), write, this, &index, &error) != VS_OK) {
            if (failure) std::rethrow_exception(failure);
            vsim::Json cause(error.json);
            const bool device = error.code != VS_BUDGET && cause.root()["module"].str() == "gpu";
            // The next frame needs a device. After the last one nothing does.
            if (device && status == VS_OK && last < end) {
              if (auto result = recover(); result != VS_OK) {
                status = result;
                break;
              }
              began = Timer::now();
              continue;
            }
            if (device) unsaved = error.json;
            throw std::runtime_error(cause.root()["message"].str());
          }
          fs::create_directories(dir);
          fs::rename(staged, pack);
          placed = true;
          publish_text(row, index);
          ++saves;
          // It is in place. The one before goes, unless somebody asked for it.
          // There is no other such one: it went the same way.
          if (spare(before)) retire(*w, before);
        } catch (const std::exception &e) {
          failure = nullptr;
          problem = e.what();
          for (auto &path : {staged, Path(row).concat(".tmp")}) remove(path);
          if (placed) remove(pack);
          retire_checkpoint(*w, last, true);
        }
        break; // the one before still serves
      }
      saved = Timer::now();
      save_time = saved - began;
      if (needed && !problem.empty()) {
        if (problem.back() == '.') problem.pop_back();
        warn("Checkpoint " + std::to_string(last) + " could not be saved: " + problem + ". No frame is missing.");
      }
    } while (status == VS_OK && last < end);
    auto done = Timer::now();
    if (failure) status = interrupted_field ? VS_CANCELLED : VS_ERROR;
    std::string failure_json;
    if (status == VS_ERROR) {
      try {
        if (failure) std::rethrow_exception(failure);
        failure_json = error.json;
      } catch (const Error &e) {
        failure_json = vsim::error_json(e);
      } catch (const std::exception &e) {
        failure_json = vsim::error_json(Error("cli.io", e.what(), "Check take storage and host connection"));
      }
    }

#ifdef PHYSIKA_TEST_FAULT
    fault::end(output.path, status, last, failure_json);
#endif
    unspent = disk_left(*w);
    auto describe = [&] {
      vsim::Json stats(diagnostics(*w));
      vsim::Output out;
      auto report = out.val(stats.root());
      for (auto& [key,value] : physika::cli::metrics(*w)) out.put(report,key,value);
      if (!failure_json.empty()) out.put(report, "error", vsim::Json(failure_json).root());
      out.put(report, "ok", status == VS_OK);
      out.put(report, "cancelled", status == VS_CANCELLED);
      out.put(report, "last_tick", last);
      out.put(report, "resumable", newest(*w) >= 0);
      if (newest(*w) >= 0) out.put(report, "resume_tick", newest(*w));
      if (!unsaved.empty()) out.put(report, "checkpoint_error", vsim::Json(unsaved).root());
      out.put(report, "threads", threads);
      out.put(report, "frames", uint64_t(end)+1);
      out.put(report, "peak_bytes", peak_bytes());
      auto timings = out.put(report, "timings", out.obj());
      auto seconds = [&](const char *name, auto duration) {
        double t = std::chrono::duration<double>(duration).count();
        out.put(report, name, t);
        out.put(timings, name, t);
      };
      seconds("parse_seconds", parsed-start);
      seconds("build_seconds", built-parsed);
      seconds("sim_seconds", done-built);
      if (!recoveries.empty()) {
        auto rows = out.put(report, "recoveries", out.arr());
        for (auto &r : recoveries) {
          vsim::Json cause(r.error);
          auto row = out.val(cause.root());
          out.put(row, "tick", r.tick);
          out.put(row, "from", r.from);
          out.append(rows, row);
        }
      }
      auto messages = out.put(report, "warnings", out.arr());
      for (const auto &message : warnings) out.append(messages, message);
      auto path = output.path.u8string();
      out.put(report, "take", path);
      out.append(out.put(report, "outputs", out.arr()), path);
      out.put(out.put(report, "modules", out.obj()), "rigid", stats.root());
      return out.dump(report);
    };
    auto text = describe();
    try {
      publish_text(output.path / "report.json", text);
    } catch (const std::exception &e) {
      // The checkpoint stays, and so does the error of a bake that ended before.
      if (status == VS_OK) throw;
      warn(std::string("The report could not be written: ") + e.what() + ".");
    }
    if (!failure_json.empty()) throw failure_json;
    std::cout << "DONE " << text << std::endl;
    return status;
  }
};

// The default worker count: the CPUs this process may run on, not every CPU in
// the machine, so taskset, containers and CI quotas don't oversubscribe them.
static int available_cpus() {
#ifdef __linux__
  int count = 0;
  for (int cpus = CPU_SETSIZE; cpus <= (1 << 20); cpus *= 2) {
    cpu_set_t *set = CPU_ALLOC(cpus);
    if (!set) break;
    const size_t bytes = CPU_ALLOC_SIZE(cpus);
    const bool read = sched_getaffinity(0, bytes, set) == 0;
    const int error = errno;
    if (read) count = CPU_COUNT_S(bytes, set);
    CPU_FREE(set);
    if (read || error != EINVAL) break;
  }
  // cgroup v2 CPU bandwidth: the tightest cpu.max from this cgroup up to the root.
  std::ifstream membership("/proc/self/cgroup");
  for (std::string line; std::getline(membership, line);) {
    if (line.rfind("0::/", 0) != 0) continue;
    for (auto dir = line.substr(3);; dir.resize(dir.rfind('/'))) {
      std::ifstream limit("/sys/fs/cgroup" + dir + "/cpu.max");
      std::string quota;
      double period = 0;
      if (limit >> quota >> period && quota != "max" && period > 0) {
        char *end = nullptr;
        const double share = std::strtod(quota.c_str(), &end);
        if (*end == '\0' && share > 0) count = int(std::min<double>(count, std::ceil(share / period)));
      }
      if (dir.empty()) break;
    }
  }
  return std::max(1, count);
#else
#ifdef _WIN32
  // A process confined to part of its processor group reports that subset. An
  // unconfined process reports its whole group, or zero once it spans groups.
  DWORD_PTR process = 0, system = 0;
  if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process && process != system)
    return int(std::bitset<sizeof process * 8>(process).count());
#endif
  // macOS has no affinity masks.
  return int(std::max(1u, std::thread::hardware_concurrency()));
#endif
}

// Speculative work runs only in the child, and submits no GPU commands.
static bool can_warm() {
#ifdef _WIN32
  SYSTEM_POWER_STATUS power{};
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof memory;
  if (GetSystemPowerStatus(&power) && power.ACLineStatus == 0) return false;
  if (GlobalMemoryStatusEx(&memory) && (memory.dwMemoryLoad >= 90 || memory.ullAvailPhys < (2ull << 30))) return false;
#elif defined(__APPLE__)
  if (auto info = IOPSCopyPowerSourcesInfo()) {
    auto type = IOPSGetProvidingPowerSourceType(info);
    bool battery = type && CFEqual(type, CFSTR(kIOPSBatteryPowerValue));
    CFRelease(info);
    if (battery) return false;
  }
  int level = 0;
  size_t size = sizeof level;
  if (!sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0) && level > 1) return false;
#elif defined(__linux__)
  std::error_code ec;
  for (auto &entry : fs::directory_iterator("/sys/class/power_supply", ec)) {
    std::string status;
    if (std::ifstream(entry.path() / "status") >> status && status == "Discharging") return false;
  }
  std::ifstream mem("/proc/meminfo");
  std::string key, unit;
  uint64_t kb, total = 0;
  while (mem >> key >> kb >> unit) {
    if (key == "MemTotal:") total = kb;
    if (key == "MemAvailable:") return kb >= std::max<uint64_t>(total / 10, 2u << 20);
  }
#endif
  return true;
}

using deformable::Preparation;
static std::unique_ptr<gpu::Device> prepare_device(const std::atomic<bool> &requested, Preparation plan) {
  if (requested) return {};
  auto device = gpu::open();
  auto &caps = device->limits();
  if (!requested && !caps.software) {
    if (plan != Preparation::idle) {
      deformable::warm(*device, plan);
      return device;
    }
    if (gpu::supports_smoke(caps.bindings, caps.binding_bytes)) smoke::warm_kernels(*device, true);
    if (!requested && can_warm()) liquid::warm_liquid(*device);
    if (!requested && can_warm()) deformable::warm(*device, plan);
  }
  return device;
}

static std::unique_ptr<gpu::Device> warm(const std::atomic<bool> &requested) {
#ifdef _WIN32
  if (!SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)) return {};
  struct RestorePriority {
    ~RestorePriority() { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END); }
  } restore;
#elif defined(__APPLE__)
  if (pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0)) return {};
#elif defined(__linux__)
  sched_param params{};
  int policy = sched_getscheduler(0);
  if (policy != SCHED_OTHER || sched_setscheduler(0, SCHED_BATCH, &params)) return {};
#endif
  if (requested || !can_warm()) return {};
#ifdef __APPLE__
  // First mapping of a freshly installed native codec can spend hundreds
  // of milliseconds in macOS validation. Pay it here, off Blender's UI
  // thread. Resolve only the sibling of the loaded engine image.
  Dl_info image{};
  if (dladdr(reinterpret_cast<const void *>(&warm), &image) && image.dli_fname) {
    auto codec = Path(image.dli_fname).parent_path() / "physika_vsim_native.bin";
    if (codec.is_absolute()) {
      if (auto lib = dlopen(codec.c_str(), RTLD_LOCAL | RTLD_LAZY)) dlclose(lib);
    }
  }
#endif
  return prepare_device(requested, Preparation::idle);
}

static int worker(std::istream &host) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
#endif
  // Keep driver stderr out of the protocol, including while the host
  // has no outstanding request and is not draining the reply pipe.
  diagnostic_stream = &std::cout;
  gpu::Session session;
  auto argument = [&] {
    std::string value;
    if (!std::getline(host, value, '\0') || host.eof() || value.empty())
      throw Error("cli.pipe", "Truncated worker request", "Restart the bake");
    return value;
  };
  // The last SAMPLE reply may leave its trailing newline in the host
  // buffer. Only command names skip whitespace. Paths are opaque bytes.
  while (host >> std::ws && !host.eof()) {
    auto command = argument();
    if (command == "warm" || command == "prepare-contact" || command == "prepare-sheet") {
      session.prepare([&, command] {
        // Capture and device preparation can overlap. An arriving bake
        // still needs these pipelines even if opening outlasts capture.
        if (command == "prepare-contact") return prepare_device(false, Preparation::contact);
        if (command == "prepare-sheet") return prepare_device(false, Preparation::sheet);
        return warm(session.requested);
      });
      continue;
    }
    if (command == "build") {
      std::cout << "BUILD " << PHYSIKA_BUILD << "\nEND" << std::endl;
      continue;
    }
    if (command == "ready") {
      session.join();
      std::cout << "READY" << std::endl;
      continue;
    }
    session.requested = true;
    auto source = fs::u8path(argument());
    auto target = fs::u8path(argument());
    if (command == "study") {
      liquid::study(source, target, &session);
    } else if (command == "cloth-v2") {
      auto folder = fs::u8path(argument());
      auto tick = std::stoul(argument());
      auto threads = std::stoul(argument());
      // Keep a single hash block in memory. Longer captures stay on
      // disk so retries and checkpoint seeks have bounded memory cost.
      auto bytes = std::stoul(argument());
      if (bytes > (1u << 20)) return 1;
      std::unique_ptr<std::istream> input;
      if (bytes) {
        std::string block(bytes, 0);
        if (!host.read(block.data(), bytes)) return 1;
        input = std::make_unique<std::istringstream>(block);
      } else {
        input = std::make_unique<std::ifstream>(source, std::ios::binary);
      }
      // Hold through playback installation and retirement by the parent.
      WriterLock lock(folder, "cloth");
      if (fs::is_symlink(folder)) throw Error("cloth.link", "Linked restart folder", "Remove the link");
      fs::create_directory(folder);
      auto device = cloth::solve(*input, target, folder, tick,
                                 std::min<unsigned long>(threads, available_cpus()), &session,
                                 [](uint32_t tick) {
                                   static thread_local Timer::time_point last;
                                   auto now = Timer::now();
                                   if (tick != UINT32_MAX)
                                     std::cout << "FRAME " << tick << std::endl;
                                   else if (now - last >= std::chrono::seconds(1))
                                     std::cout << "WORK" << std::endl;
                                   else
                                     return;
                                   last = now;
                                 });
      std::cout << "DEVICE " << device.substr(0, device.find_first_of("\r\n")) << "\n";
      std::cout << "CLOTH" << std::endl;
      if (argument() != "release") return 1;
#ifndef _WIN32
      fs::remove(lock.path);
#endif
    } else {
      bool live = command == "export";
      if ((!live && command != "bake" && command != "liquid") ||
          (live && source != "gas" && source != "flows" && source != "liquid"))
        throw Error("cli.pipe", "Invalid worker request", "Check the extension version");
      // Blender can die before the next progress write. Keep the take
      // protected until this worker has drained its last publication.
      std::optional<WriterLock> writer;
      Bake bake(host, source, target);
      if (command == "liquid") {
        writer.emplace(target.parent_path().parent_path() / "worker", "liquid");
        bake.retained = true;
        auto tick = argument();
        if (tick != "-") bake.resume = std::stoul(tick);
      }
      if (auto status = bake.run(std::clamp(available_cpus(), 1, 256), live, &session)) return status;
    }
    // DONE is the report. END commits the complete request only after
    // world teardown and device retirement. Any exception ends the pipe.
    session.finish();
    if (!(std::cout << "END" << std::endl)) return 1;
  }
  return 0;
}

// One device query covers the current domain and its smaller alternatives.
// Count source support through the solver without allocating any particles.
static int liquid_plan(std::istream &host) {
  std::string line;
  std::getline(host,line);
  vsim::Json input(line);
  auto device=gpu::open();
  auto &limits=device->limits();
  vsim::Output out;
  auto result=out.obj();
  out.put(result,"budget",limits.budget);
  out.put(result,"binding",std::min<uint64_t>(limits.binding_bytes,UINT32_MAX));
  if(limits.bindings<liquid::liquidBindings)
    out.put(result,"warning","GPU cannot bind enough buffers for liquid.");
  out.put(result,"identity",hex(core::hash({limits.identity.data(),limits.identity.size()})));
  out.put(result,"build",PHYSIKA_BUILD);
  auto levels=out.put(result,"levels",out.obj());
  input.root().items([&](auto key,vsim::Value row) {
    Record record;
    float h=row["voxel"].scalar();
    vsim::check(h>=.0001f && h<=1,"liquid voxel");
    record.parameters["voxel"]=h;
    record.parameters["apic"]=row["apic"].number(1);
    record.profile["viscosity"]=row["viscosity"].scalar();
    record.whitewater.types=row["secondary"].number(7);
    vsim::liquid_boxes(row,record);
    auto level=out.put(levels,std::string(key),out.obj());
    try {
      auto plan=liquid::initial_memory(std::move(record));
      out.put(level,"bytes",plan.device);
      out.put(level,"largest",plan.largest);
    } catch(const Error &e) {
      if(e.code!="liquid.capacity") throw;
      out.put(level,"error",e.what());
    }
  });
  std::cout<<out.dump(result)<<std::endl;
  return 0;
}

static int run(int argc, Path::value_type **argv) {
  const bool serve = argc == 2 && Path(argv[1]) == "--worker-v1";
#ifdef _WIN32
  auto &host = std::cin;
#else
  HostBuffer buffer(serve);
  std::istream host(&buffer);
#endif
  if (serve) return worker(host);
  if (argc == 2 && Path(argv[1]) == "--liquid-plan") return liquid_plan(host);
#ifdef _WIN32
  if (argc == 3 && Path(argv[1]) == "--check-replacement") {
    check_replacement(argv[2]);
    return 0;
  }
  if (argc == 4 && Path(argv[1]) == "--publish") {
    publish_file(argv[2], argv[3]);
    return 0;
  }
#endif
  if ((argc == 4 || argc == 5) && Path(argv[1]) == "--particles") {
    if (argc == 5 && Path(argv[4]) != "gpu") throw std::runtime_error("Expected gpu device");
    WriterLock lock(fs::weakly_canonical(argv[3]), "particles");
    return particles::solve(argv[2], argv[3], available_cpus(), argc == 5);
  }
  if (argc == 2 && Path(argv[1]) == "--fracture") return fracture::cut();
  if (argc == 2 && Path(argv[1]) == "--surface") return fracture::surface();
  if (argc == 4 && Path(argv[1]) == "inspect" && Path(argv[3]) == "--json") {
    std::cout << vsim::inspect(argv[2]) << std::endl;
    return 0;
  }
  const bool live = argc >= 4 && argc % 2 == 0 && Path(argv[1]) == "export" &&
                    (Path(argv[2]) == "gas" || Path(argv[2]) == "flows" || Path(argv[2]) == "liquid");
  if (live) {
    ++argv;
    --argc;
  }
  if (argc < 3 || argc % 2 == 0)
    throw Error("cli.arguments", "Invalid arguments", "Use INPUT OUTPUT [--threads N] [--checkpoint-every N] [--resume TICK]");
  Bake bake(host, argv[1], argv[2]);
  uint32_t threads = std::clamp(available_cpus(), 1, 256);
  for (int i = 3; i < argc; i += 2) {
    auto option = Path(argv[i]);
    auto count = Path(argv[i+1]).u8string();
    auto end = count.data() + count.size();
    uint32_t n = 0;
    auto r = std::from_chars(count.data(), end, n);
    if (r.ec != std::errc() || r.ptr != end || (!n && option != "--resume") || (option == "--threads" && n > 256))
      throw Error("cli.arguments", "Invalid value", "Use 1 to 256 threads, a positive interval or a saved tick");
    if (option == "--threads") threads = n;
    else if (option == "--checkpoint-every") bake.every = n;
    else if (!live && option == "--resume") bake.resume = n;
    else throw Error("cli.arguments", "Invalid option", "Check command line options");
  }
  for (int signal : {SIGINT, SIGTERM}) {
#ifdef _WIN32
    std::signal(signal, [](int) { cancelled = 1; });
#else
    // Do not restart a blocking host-field read on cancellation.
    struct sigaction action{};
    action.sa_handler = [](int) { cancelled = 1; };
    sigemptyset(&action.sa_mask);
    sigaction(signal, &action, nullptr);
#endif
  }
  return bake.run(threads, live);
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
  std::signal(SIGXFSZ, SIG_IGN);
#endif
  try {
    return run(argc, argv);
  } catch (const std::string &json) {
    *diagnostic_stream << "ERROR " << json << '\n';
  } catch (const Error &e) {
    *diagnostic_stream << "ERROR " << vsim::error_json(e) << '\n';
  } catch (const std::bad_alloc &) {
    *diagnostic_stream << "ERROR budget bake.memory 0 Out of memory. Reduce scene size.\n";
  } catch (const std::exception &e) {
    *diagnostic_stream << "ERROR " << vsim::error_json(Error("cli.io", e.what(), "Check input and output paths and disk space")) << '\n';
  }
  return 1;
}
