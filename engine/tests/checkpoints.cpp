// SPDX-License-Identifier: MIT OR Apache-2.0
// Which checkpoints a bake keeps, and that none of them can cost it a frame.
// Nothing here makes a device fail: see recovery.py for that.
#define main physika_main
#define wmain physika_main
#include "physika_engine.cpp"
#undef main
#undef wmain
#ifndef _WIN32
#include <sys/resource.h>
#endif

static void check(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}
using Files = std::map<std::string, std::string>;
static Files files(const Path &take) {
  Files result;
  if (!fs::exists(take)) return result;
  for (auto &entry : fs::recursive_directory_iterator(take))
    if (entry.is_regular_file() && entry.path().filename() != "report.json")
      result[fs::relative(entry.path(), take).generic_u8string()] = read_text(entry.path());
  return result;
}
static bool frames(const Files &a, const Files &b) {
  auto only = [](Files f) {
    for (auto it = f.begin(); it != f.end();) it = it->first.find("checkpoint") != std::string::npos ? f.erase(it) : std::next(it);
    return f;
  };
  return only(a) == only(b);
}
static size_t indexes(const Files &f) {
  return std::count_if(f.begin(), f.end(), [](auto &p) { return p.first.rfind("checkpoints/", 0) == 0; });
}

struct Result {
  Files files;
  int64_t last = -1, end = 0;
  size_t saves = 0, warnings = 0;
  uint64_t unspent = 0;
  int status = VS_ERROR;
  std::string report, error, code;
  bool ok = false, skipped = false;
  bool has(const std::string &text) const { return report.find(text) != std::string::npos; }
  // What the report says that one can go on from is what lies there.
  void honest(const std::string &what) const {
    int64_t newest = -1;
    for (auto &[name, data] : files)
      if (name.rfind("checkpoints/", 0) == 0) newest = std::max<int64_t>(newest, std::stoll(name.substr(12)));
    check(indexes(files) == size_t(std::count_if(files.begin(), files.end(), [](auto &f) {
      return f.first.rfind("packs/checkpoint-", 0) == 0;
    })), what + ": a checkpoint without its index or its pack");
    if (newest < 0) check(has("\"resumable\":false") && !has("resume_tick"), what + ": nothing to resume from, but the report says so");
    else check(has("\"resumable\":true") && has("\"resume_tick\":" + std::to_string(newest) + ","), what + ": resumable from " + std::to_string(newest) + ", but the report doesn't say so");
  }
};
static Path take;
static bool always(const vs_world &) { return true; }
static bool never(const vs_world &) { return false; }
static bool blocked(const vs_world &) {
  // Nothing can be written where a folder with something in it stands.
  for (int k = 0; k < 100; ++k)
    fs::create_directories(take / "packs" / ("checkpoint-" + vsim::pack_name(k) + ".pack.tmp") / "taken");
  return true;
}
// The name of the last index is taken.
static bool taken(const vs_world &) {
  fs::create_directories(take / "checkpoints" / "000015.json" / "taken");
  return true;
}
// Somebody else's file stands where the pack of the last checkpoint would go, and it can't be written.
static bool foreign(const vs_world &) {
  fs::create_directories(take / "packs" / "checkpoint-000015.pack.tmp" / "taken");
  std::ofstream(take / "packs" / "checkpoint-000015.pack") << "not yours";
  return true;
}
static bool nowhere(const vs_world &w) {
  fs::create_directories(take / "report.json.tmp" / "taken");
  return always(w);
}
// The report can't be written, now or later.
static bool unreported(const vs_world &) {
  fs::create_directories(take / "report.json.tmp" / "taken");
  return false;
}
static Bake *baking = nullptr;
static int64_t at = -1;
static int64_t tick_of(const char *json) { return std::strtoll(json + std::strlen("{\"tick\":"), nullptr, 10); }
// Saves nothing from tick 4 on, and is cancelled within tick 7.
static int within(const char *json) {
  at = tick_of(json);
  if (at == 4) baking->interval = std::chrono::hours(1);
  if (at == 7 && std::strstr(json, baking->every ? "\"liquid_steps\":1}" : "submitted")) cancelled = true;
  return cancelled;
}
static int before_six(const char *json) {
  if (tick_of(json) == 6) cancelled = true;
  return cancelled;
}
static int watch(const char *json) { return at = tick_of(json), 0; }
// The device gives up while the state after the last frame is read back.
static int gives_up(vs_world *w, vs_write_chunk write, void *ctx, const char **index, vs_error *error) {
  if (at < 15) return vs_save(w, write, ctx, index, error);
  *index = nullptr;
  *error = {VS_INVALID, R"({"ok":false,"code":"gpu.hang","module":"gpu","message":"It stopped.","fix":"","path":"","target":"","detail":"raw"})"};
  return VS_ERROR;
}
// Every frame is a chance to save.
static Result bake(const Path &source, bool (*wanted)(const vs_world &) = nullptr, uintmax_t room = UINTMAX_MAX,
                   const std::function<void(Bake &)> &also = {}, gpu::Session *session = nullptr, const Path &keep = {}) {
  Result r;
  cancelled = false;
  at = -1;
  std::istringstream host;
  {
    Bake b(host, source, take);
    b.interval = {};
    b.share = 0;
    b.room = room;
    if (wanted) b.wanted = wanted;
    baking = &b;
    if (also) also(b);
    try {
      r.status = b.run(2, false, session);
      r.ok = r.status == VS_OK;
    } catch (const std::string &json) {
      r.error = json;
      r.code = vsim::Json(json).root()["code"].str();
    } catch (const Error &e) {
      r.error = r.code = e.code;
    } catch (const std::exception &e) {
      r.error = e.what();
    }
    r.last = b.last;
    r.end = b.end;
    r.saves = b.saves;
    r.unspent = b.unspent;
    r.warnings = std::count_if(b.warnings.begin(), b.warnings.end(), [](auto &w) { return w.rfind("Checkpoint ", 0) == 0; });
  }
  r.files = files(take);
  if (fs::exists(take / "report.json")) r.report = read_text(take / "report.json");
  r.skipped = r.has("\"gas_skipped\":true");
  cancelled = false;
  if (keep.empty()) fs::remove_all(take);
  else fs::rename(take, keep);
  return r;
}

int main(int argc, char **argv) try {
  check(argc == 4, "Expected the fire, the falling pair and a folder");
#ifndef _WIN32
  std::signal(SIGXFSZ, SIG_IGN);
#endif
  const Path fire = argv[1], pair = argv[2], parent = argv[3];
  fs::create_directories(parent);
  // Only remove a directory this invocation created, even on a repeated CTest run.
  Path root = parent / "checkpoint-test";
  for (unsigned i = 1; !fs::create_directory(root); ++i)
    root = parent / ("checkpoint-test-" + std::to_string(i));
  struct Scratch {
    Path path;
    ~Scratch() { std::error_code ec; fs::remove_all(path, ec); }
  } scratch{root};
  take = root / "take";

  // Only a bake on the Mac's graphics keeps one on its way.
  auto plain = bake(fire);
  check(plain.ok && plain.last == plain.end && indexes(plain.files) == 1, "a plain bake");
#ifdef __APPLE__
  const bool useful = !plain.skipped;
#else
  const bool useful = false;
#endif
  check(plain.saves == (useful ? size_t(plain.end) : 1), "checkpoints that nothing can use, or none where they are of use");
  auto rigid = bake(pair);
  check(rigid.ok && rigid.saves == 1, "checkpoints for a bake without graphics");
  auto kept = bake(fire, always);
  check(kept.ok && kept.saves == size_t(kept.end) && kept.files == plain.files, "other bytes with checkpoints on the way");

  // Not one can be written.
  auto none = bake(fire, blocked);
  check(none.ok && !none.saves && !indexes(none.files) && none.warnings == 1, "a bake that ended over its checkpoint");
  check(frames(none.files, plain.files), "other frames without checkpoints");

#ifndef _WIN32
  // The disk refuses what is larger than any other file.
  uintmax_t checkpoint = 0, other = 0;
  for (auto &[name, data] : plain.files) {
    auto &size = name.find("checkpoint-") != std::string::npos ? checkpoint : other;
    size = std::max<uintmax_t>(size, data.size());
  }
  if (checkpoint > other + 1) {
    rlimit before{};
    getrlimit(RLIMIT_FSIZE, &before);
    rlimit limit{rlim_t(checkpoint - 1), before.rlim_max};
    setrlimit(RLIMIT_FSIZE, &limit);
    auto refused = bake(fire, always);
    setrlimit(RLIMIT_FSIZE, &before);
    check(refused.ok && frames(refused.files, plain.files) && refused.warnings == 1, "a bake that ended over a refused write");
    std::cout << "PASS a refused write\n";
  }
#endif

  // Whatever keeps the last checkpoint from its place, the one before stays, and the disk is counted right.
  // All get the same room, as others write to the real disk meanwhile.
  const uintmax_t same = 64 << 20;
  const auto bytes = [](const Result &r, const char *tick) { return r.files.at(std::string("packs/checkpoint-") + tick + ".pack").size(); };
  auto once = bake(fire, always, same), named = bake(fire, taken, same), theirs = bake(fire, foreign, same);
  for (auto *r : {&named, &theirs})
    check(r->ok && r->warnings == 1 && frames(r->files, plain.files) && r->has("\"resume_tick\":14,") &&
          r->files.count("checkpoints/000014.json") && r->unspent + bytes(*r, "000014") == once.unspent + bytes(once, "000015"),
          "a checkpoint that failed cost the one before, or the disk is counted wrong");
  check(!named.files.count("packs/checkpoint-000015.pack") && theirs.files.at("packs/checkpoint-000015.pack") == "not yours",
        "a pack without its index is left, or somebody's file is gone");
  // A finished bake whose report can't be written ends with that error and keeps its last checkpoint, as in 0.4.0.
  auto silent = bake(fire, nowhere, same);
  check(!silent.ok && silent.last == silent.end && silent.files.count("checkpoints/000015.json") && silent.files.count("packs/checkpoint-000015.pack"),
        "a report cost a finished bake its last checkpoint");
  std::cout << "PASS a good checkpoint stays\n";

  // Blender's worker keeps nothing at the end.
  {
    gpu::Session session;
    auto worker = bake(fire, never, UINTMAX_MAX, {}, &session);
    check(worker.ok && !worker.saves && !indexes(worker.files) && frames(worker.files, plain.files), "a checkpoint that nobody can use");
    worker.honest("the worker");
    // Nor the latest one on the way, where it keeps some.
    auto rolling = bake(fire, always, UINTMAX_MAX, {}, &session);
    check(rolling.ok && rolling.saves == size_t(rolling.end) - 1 && !indexes(rolling.files) && frames(rolling.files, plain.files),
          "the worker left its latest checkpoint behind");
    rolling.honest("the worker with checkpoints on the way");
  }

  // All frames are there. The device can't cost them any more.
  auto lost = bake(fire, always, UINTMAX_MAX, [](Bake &b) { b.progressed = watch; b.save = gives_up; });
  check(lost.ok && frames(lost.files, plain.files) && lost.warnings == 1 && lost.has("\"checkpoint_error\":{") && lost.has("\"detail\":\"raw\""),
        "a finished bake lost over its last checkpoint");
  lost.honest("a device lost at the end");

  // A cancel within a frame leaves the checkpoint that there is.
  const auto pour = root / "pour", stopped = root / "stopped";
  fs::copy(pair, pour, fs::copy_options::recursive);
  auto manifest = read_text(pour / "manifest.json");
  auto put = [&](const std::string &old, const std::string &now) {
    auto i = manifest.find(old);
    check(i != manifest.npos, "Another manifest than expected: " + old);
    manifest.replace(i, old.size(), now);
  };
  put(R"([{"ticks":2,"dt":"1/10"}])", R"([{"ticks":10,"dt":"1/24"}])");
  put(R"("intent":[])", R"("intent":[{"kind":"liquid","name":"Feed","material":"water","targets":["A"],"voxel":0.1,
    "timesteps":{"cfl":2,"min":4,"max":4},"profile":{"density":1000,"viscosity":0.000001},"x":1,"y":0,"z":2,"sx":0.2,"sy":0.2,"sz":0.1,"vx":0,"vy":0,"vz":-2,"inflow":1}])");
  put(R"("schemas":{)", R"("schemas":{"liquid.0":[{"name":"P","type":"f32x3","roles":3,"unit":"m"},
    {"name":"v","type":"f32x3","roles":3,"unit":"m/s"},{"name":"liquid.weight","type":"f32","roles":3,"unit":""},
    {"name":"liquid.area","type":"f32","roles":3,"unit":"m2"},{"name":"liquid.gas_volume","type":"f32","roles":3,"unit":"m3"},{"name":"liquid.age","type":"f32","roles":3,"unit":"s"},
    {"name":"liquid.phase","type":"u32","roles":3,"unit":""},{"name":"liquid.id","type":"u64","roles":3,"unit":""}],)");
  fs::remove(pour / "manifest.json");
  std::ofstream(pour / "manifest.json", std::ios::binary) << manifest;
  auto whole = bake(pour, never);
  if (!whole.ok) {
    check(whole.last < 0 && whole.code == "gpu.absent", "liquid startup or bake failed: " + whole.error);
    std::cout << "SKIP a cancel within a frame: no device for a liquid\n";
  } else {
    for (int every : {0, 4}) {
      fs::remove_all(stopped);
      auto cut = bake(pour, every ? never : always, UINTMAX_MAX, [=](Bake &b) { b.every = every; b.progressed = within; }, nullptr, stopped);
      const std::string what = every ? "cancelled with checkpoints asked for" : "cancelled with the latest kept";
      check(cut.status == VS_CANCELLED && cut.last == 6, what + ": not within tick 7");
      cut.honest(what);
      const int64_t from = every ? 4 : 3;
      check(cut.has("\"resume_tick\":" + std::to_string(from) + ","), what + ": the checkpoint is gone");
      check(cut.has("Stopped within tick 7, which can't be saved. Resume from tick " + std::to_string(from) + "."), what + ": without a word");
      auto on = bake(stopped, never, UINTMAX_MAX, [=](Bake &b) { b.resume = from; });
      check(on.ok && frames(on.files, whole.files), what + ": other frames after going on");
    }
    std::cout << "PASS a cancel within a frame\n";
  }

  // A disk that is full in frame 5, right after the checkpoint of frame 4, and a report that finds no room: what one can
  // resume from stays, and the error is that of the disk.
  // Disk use is not monotone in the initial budget. A smaller disk
  // can skip a large gas checkpoint and then fit many more frames.
  // Have another writer use the remaining space as tick 5 starts.
  auto ended = bake(fire, unreported, same, [](Bake &b) {
    b.every = 4;
    b.progressed = [](const char *json) {
      if (tick_of(json) == 5) {
        auto &world = *baking->volumes.world;
        charge_output(world, disk_left(world));
      }
      return 0;
    };
  });
  check(ended.last == 4 && ended.status == VS_ERROR, "the disk isn't full in frame 5, but after " + std::to_string(ended.last));
  check(ended.files.count("checkpoints/000004.json") && ended.files.count("packs/checkpoint-000004.pack"),
        "a report took the checkpoint that was asked for");
  check(ended.error.find("world.disk") != std::string::npos, "another error than the disk's: " + ended.error);
  auto stop = bake(fire, unreported, same, [](Bake &b) { b.progressed = before_six; });
  check(stop.status == VS_CANCELLED && stop.last == 5 && stop.files.count("checkpoints/000005.json"), "a report cost a cancelled bake its checkpoint");
  std::cout << "PASS a report without room\n";

  // At every size of the disk it comes as far as a bake without any.
  uintmax_t total = 0;
  for (auto &file : plain.files) total += file.second.size();
  size_t full = 0, late = 0;
  bool kept_all = true;
  const int steps = plain.skipped ? 60 : 8;
  for (int i = 1; i <= steps + 2; ++i) {
    auto room = total * i / steps;
    auto without = bake(fire, never, room);
    auto with = bake(fire, always, room);
    // Where some were asked for there are no others, so none of ours can take their room. Those stay, and the bake knows them.
    auto asked = bake(fire, always, room, [](Bake &b) { b.every = 4; }), alone = bake(fire, never, room, [](Bake &b) { b.every = 4; });
    check(asked.saves == alone.saves && asked.last == alone.last && asked.files == alone.files, "one of ours beside those that were asked for, with " + std::to_string(room) + " bytes");
    if (asked.last >= 0) asked.honest("disk of " + std::to_string(room) + " bytes");
    for (int64_t k = 4; k <= asked.last && k < asked.end; k += 4)
      kept_all &= asked.files.count("checkpoints/" + vsim::pack_name(k) + ".json") || asked.warnings;
    // What a host's fields need stays, as in 0.4.0, whatever a frame would like.
    auto host = bake(fire, always, room, [](Bake &b) { b.sampled = always; });
    for (const auto *result : {&without, &with, &asked, &alone, &host})
      check(!result->skipped || plain.skipped, "gas lost its device during the disk sweep with " +
            std::to_string(room) + " bytes, last tick " + std::to_string(result->last) + ": " + result->error);
    check(host.last < 1 || indexes(host.files), "a host's checkpoint is gone with " + std::to_string(room) + " bytes");
    check(with.ok == without.ok && with.last >= without.last, "frames lost to a checkpoint with " + std::to_string(room) + " bytes");
    if (!with.ok) ++full;
    else {
      check(frames(with.files, plain.files), "other frames on a small disk");
      late += with.warnings;
    }
  }
  check(full && full < size_t(steps), "no disk was too small, or all");
  check(kept_all, "a checkpoint that was asked for is gone, without a word");
  std::cout << "PASS checkpoints: " << (useful ? "kept" : "none") << " here, disk full in " << full << " of " << steps + 2
            << ", without the last one in " << late << std::endl;
  return whole.ok ? 0 : 77;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
