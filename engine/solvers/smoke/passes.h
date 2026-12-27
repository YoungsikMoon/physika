// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
namespace physika::smoke {
// Sources a threadgroup marches to per emission dispatch, emitCost/emitNear in
// the kernel. A nearby source costs up to about 10 microseconds per thread on
// an M5 Max, measured on a 128-bond dust burst, and five times that on an M2.
// 64 keeps the longest threadgroup near 0.6 ms on the M5 and a few
// milliseconds on the M2.
constexpr uint32_t emitSources = 64;
constexpr uint32_t emitRows = 512;  // whole tiles in one dispatch
struct Walk {
  uint32_t row, count;  // a tile and how many sources of this window it walks
};
struct Emit {
  uint32_t pass, row, rows, units;
};
// Each emitting cell walks every source binned to its tile, and a threadgroup
// cannot be preempted. A burst of thousands of sources made single
// threadgroups run tens of milliseconds, beyond the window in which macOS can
// stop compute work (a CDM kill timeout). So each threadgroup gets through at
// least emitSources of its tile's sources per pass, in order. The first pass
// covers all `active` rows. Later ones run on the first rows of `walks`, which
// keeps only the tiles that can have more, the longest first: there are as
// many passes as the longest walk needs, however many tiles fill up. `whole`
// puts everything into one pass.
inline std::vector<Emit> emission(std::vector<Walk>& walks, uint32_t active, bool whole) {
  std::vector<Emit> result;
  auto slice = [&](uint32_t count, uint32_t pass) {
    return whole ? count : std::min(count - pass * emitSources, emitSources);
  };
  // Even a sparse grid has to finish its longest serial walk. Model at least
  // one wave of 16 tiles (8192 cells) in parallel, then scale with total
  // visits for wider grids.
  auto units = [](uint32_t rows, uint64_t total, uint64_t longest) {
    return uint32_t(std::min<uint64_t>(UINT32_MAX, rows + std::max(total, 16 * longest)));
  };
  struct Visits {
    uint64_t total = 0, longest = 0;
  };
  std::vector<Visits> visits((active + emitRows - 1) / emitRows);
  for (auto w : walks) {
    auto& v = visits[w.row / emitRows];
    v.total += slice(w.count, 0);
    v.longest = std::max<uint64_t>(v.longest, slice(w.count, 0));
  }
  for (uint32_t row = 0; row < active; row += emitRows) {
    auto& v = visits[row / emitRows];
    auto rows = std::min(active - row, emitRows);
    result.push_back({0, row, rows, units(rows, v.total, v.longest)});
  }
  walks.erase(std::remove_if(walks.begin(), walks.end(), [&](auto& w) { return whole || w.count <= emitSources; }), walks.end());
  std::stable_sort(walks.begin(), walks.end(), [](auto& a, auto& b) { return a.count > b.count; });
  auto left = uint32_t(walks.size());
  for (uint32_t pass = 1;; ++pass) {
    while (left && walks[left - 1].count <= pass * emitSources) --left;
    if (!left) return result;
    for (uint32_t row = 0; row < left; row += emitRows) {
      auto rows = std::min(left - row, emitRows);
      uint64_t total = 0;
      for (uint32_t i = row; i < row + rows; ++i) total += slice(walks[i].count, pass);
      result.push_back({pass, row, rows, units(rows, total, slice(walks[row].count, pass))});
    }
  }
}
}
