// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <vector>

namespace physika::core {
// Mesh assets contain expanded corners. Join facets along undirected
// edges, then test edge parity separately on each connected component.
// Keep the original corner indices for animated meshes and contact loads.
struct Boundaries {
  bool allOpen = false;
  uint32_t components = 0;
  std::vector<std::array<uint32_t,3>> table;
};
template<class T>
Boundaries boundaries(const std::vector<T> &xyz) {
  using Point=std::array<T,3>;
  uint32_t count = uint32_t(xyz.size()/9);
  std::vector<uint32_t> parent(count);
  auto root = [&](uint32_t i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  struct Edge { uint32_t face; bool odd; };
  std::map<std::pair<Point,Point>,Edge> edges;
  for (uint32_t i=0; i<count; ++i) {
    parent[i] = i;
    auto point = [&](int j) {
      size_t k = 9ull*i + 3*j;
      return Point{xyz[k], xyz[k+1], xyz[k+2]};
    };
    for (int j=0; j<3; ++j) {
      auto a = point(j), b = point((j+1)%3);
      if (a == b) continue;
      if (b < a) std::swap(a,b);
      auto &edge = edges.try_emplace({a,b},Edge{i,false}).first->second;
      edge.odd = !edge.odd;
      parent[root(i)] = root(edge.face);
    }
  }
  std::vector<bool> open(count);
  for (auto &[key,e] : edges) if (e.odd) open[root(e.face)] = true;
  // Store one component key per triangle in corner order. The high
  // bits mark an open surface and the first facet (for bounds resets
  // during deformation). A connected asset uses the body's own span.
  Boundaries result;
  std::vector<uint32_t> index(count,UINT32_MAX);
  for (uint32_t i=0; i<count; ++i) if (root(i)==i) ++result.components;
  result.allOpen = true;
  if (result.components==1) {
    result.allOpen = open[root(0)];
    return result;
  }
  result.table.resize((count+2)/3);
  uint32_t next=0;
  for (uint32_t i=0; i<count; ++i) {
    auto r = root(i);
    auto &key = index[r];
    bool first = key==UINT32_MAX;
    if (first) {
      key = next++;
      result.allOpen &= open[r];
    }
    result.table[i/3][i%3] = key | (open[r] ? 0x80000000u:0) | (first ? 0x40000000u:0);
  }
  return result;
}
}  // namespace physika::core
