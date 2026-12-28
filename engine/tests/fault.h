// SPDX-License-Identifier: MIT OR Apache-2.0
// Compiled into physika_engine_fault alone, never into an engine that ships:
// export-public/verify.py refuses a package that has PHYSIKA_TEST_FAULT in it.
// Once, a planted error made the card fault for real. Run it only on a Mac
// that nobody works on.
#pragma once
#include "capi/physika.h"
#include "core/vsim.h"
#include "gpu/backend.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

// PHYSIKA_TEST_FAULT="hang:12:3 victim:12:1" makes the third command buffer of
// tick 12 fail as the driver reports a hang, half of its work undone, and then
// the first one of the next time that tick 12 is solved. The buffers of a
// checkpoint count to the tick that it saves; number 0 is its first one. PHYSIKA_TEST_INTERVAL sets the
// milliseconds between checkpoints. PHYSIKA_TEST_LOG names a file that gets a
// line for each bake's begin and end, each planted error and each recovery, on
// the disk before the engine goes on. No bake begins once FILE.stop exists.
namespace fault {
struct Fault {
  const char *text;
  long tick, buffer;
};
inline std::vector<Fault> planned;
inline size_t next = 0;
inline long tick = -1, buffer = 0;
inline bool saving = false;

inline std::string quoted(const std::string &text) {
  std::string out = "\"";
  for (char c : text) {
    if (c == '"' || c == '\\') out += '\\';
    out += (unsigned char)c < 32 ? ' ' : c;
  }
  return out + '"';
}
inline void note(const std::string &event, const std::string &rest) {
  auto name = std::getenv("PHYSIKA_TEST_LOG");
  if (!name) return;
  std::ostringstream line;
  line << std::fixed << std::setprecision(3) << "{\"t\":"
       << std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()
       << ",\"pid\":" << getpid() << ",\"event\":\"" << event << '"' << rest << "}\n";
  auto text = line.str();
  int file = ::open(name, O_WRONLY | O_APPEND | O_CREAT, 0644);
  if (file < 0) return;
  if (::write(file, text.data(), text.size()) < 0) std::cerr << "FAULT log not written" << std::endl;
  ::fcntl(file, F_FULLFSYNC); // also out of the disk's own memory
  ::close(file);
}
inline void begin(const std::filesystem::path &take) {
  auto name = std::getenv("PHYSIKA_TEST_LOG");
  if (name && std::filesystem::exists(std::string(name) + ".stop"))
    throw physika::core::Error("test.stop", "The graphics were restarted", "Nothing new begins");
  note("begin", ",\"take\":" + quoted(take.u8string()));
}
// One hash for each frame, over all that belongs to it.
inline void end(const std::filesystem::path &take, int status, int64_t last, const std::string &error) {
  if (!std::getenv("PHYSIKA_TEST_LOG")) return;
  auto digest = [](const std::vector<std::filesystem::path> &files) {
    std::string all;
    for (auto &path : files) {
      std::ifstream f(path, std::ios::binary);
      std::ostringstream bytes;
      bytes << f.rdbuf();
      auto data = bytes.str();
      all += physika::core::hex(physika::core::hash({data.data(), data.size()}));
    }
    return physika::core::hex(physika::core::hash({all.data(), all.size()})).substr(0, 16);
  };
  std::vector<std::filesystem::path> grids;
  std::error_code none;
  for (auto &grid : std::filesystem::directory_iterator(take / "vdb", none)) grids.push_back(grid.path());
  std::sort(grids.begin(), grids.end());
  std::string frames;
  for (int64_t k = 0; k <= last; ++k) {
    auto name = physika::core::vsim::pack_name(k);
    std::vector<std::filesystem::path> files{take / "ticks" / (name + ".json"), take / "packs" / (name + ".pack")};
    for (auto &grid : grids) files.push_back(grid / (name + ".vdb"));
    frames += (k ? ",\"" : "\"") + digest(files) + '"';
  }
  note("end", ",\"take\":" + quoted(take.u8string()) + ",\"status\":" + std::to_string(status) + ",\"last\":" + std::to_string(last) +
       ",\"scene\":\"" + digest({take / "scene.json"}) + "\",\"error\":" + (error.empty() ? "null" : error) + ",\"frames\":[" + frames + "]");
}

inline void progress(const char *json) {
  // {"tick":4} opens a tick, {"tick":4,"submitted":2} is within it.
  if (std::strstr(json, "submitted")) return;
  tick = std::strtol(json + std::strlen("{\"tick\":"), nullptr, 10);
  buffer = 0;
}

inline const char *submit() {
  ++buffer;
  if (next == planned.size() || planned[next].tick != tick) return nullptr;
  if (planned[next].buffer ? planned[next].buffer != buffer : !saving) return nullptr;
  std::cerr << "FAULT tick " << tick << " buffer " << buffer << std::endl;
  note("planted", ",\"tick\":" + std::to_string(tick) + ",\"buffer\":" + std::to_string(buffer) + ",\"text\":" + quoted(planned[next].text));
  return planned[next++].text;
}

inline int save(vs_world *w, vs_write_chunk write, void *ctx, const char **index, vs_error *error) {
  saving = true;
  auto result = vs_save(w, write, ctx, index, error);
  saving = false;
  return result;
}

template<class Duration> void install(Duration &interval, int &share) {
  planned.clear();
  next = 0;
  tick = -1;
  if (auto plan = std::getenv("PHYSIKA_TEST_FAULT")) {
    std::istringstream words(plan);
    for (std::string kind; std::getline(words >> std::ws, kind, ':');) {
      Fault f{kind == "hang" ? "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)"
              : kind == "victim" ? "Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)"
              : kind == "ignored" ? "Ignored (for causing prior/excessive GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)"
              : "Caused GPU Address Fault Error (0000000b:kIOGPUCommandBufferCallbackErrorPageFault)", 0, 0};
      char colon;
      words >> f.tick >> colon >> f.buffer;
      planned.push_back(f);
    }
  }
  physika::gpu::fault = submit;
  if (auto ms = std::getenv("PHYSIKA_TEST_INTERVAL")) {
    interval = std::chrono::milliseconds(std::atol(ms));
    share = 0;
  }
}
} // namespace fault
