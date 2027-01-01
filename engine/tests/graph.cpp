// SPDX-License-Identifier: MIT OR Apache-2.0
// Each data-driven walk of the pressure graph kernel is bounded by the
// structure it walks. Feed it a corrupt link or count: it must stop and set
// its own fault bit (storage.slang), never loop. Valid input sets none.
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <cstdio>
#include <cstring>
#include "pressure_graph.cpp"

namespace {
constexpr uint32_t none = ~0u, meta = 64;
constexpr uint32_t levelBase(uint32_t l) { return 16 + 2 * l; }
constexpr uint32_t levelSize(uint32_t l) { return 17 + 2 * l; }

struct Graph {
  Params_0 args{};
  Row_0 rows[4]{};
  Edge_0 edges[4]{};
  uint32_t info[meta + 4]{}, links[4]{}, directory[1]{}, labels[5]{}, heads[4]{};
  uint32_t seam[1]{}, room[4]{}, shell[1]{}, dirty[4]{};
  int32_t keys[3]{};
  float aperture[1]{};
  Row_0 spareRows[1]{};
  Edge_0 spareEdges[1]{};
  Graph() {
    for (auto &r : rows) r = {0, 0, 0.f, none, none, 0};
    for (uint32_t i = 0; i < 5; ++i) labels[i] = i;
    std::fill_n(heads, 4, none);
    std::fill_n(links, 4, none);
    std::fill_n(room, 4, 0xfffffffeu);
  }
  uint32_t run(uint32_t op, uint32_t mode) {
    args = {op, 0, 1, mode, 0};
    GlobalParams_0 g{{&args, 1},       {rows, 4},         {edges, 4},        {info, meta + 4},
                     {links, 4},       {keys, 3},         {directory, 1},    {labels, 5},
                     {heads, 4},       {aperture, 1},     {aperture, 1},     {aperture, 1},
                     {seam, 1},        {spareRows, 1},    {spareRows, 1},    {spareRows, 1},
                     {spareEdges, 1},  {spareEdges, 1},   {spareEdges, 1},   {spareEdges, 1},
                     {spareEdges, 1},  {spareEdges, 1},   {spareEdges, 1},   {room, 4},
                     {shell, 1},       {dirty, 4}};
    ComputeVaryingInput range{};
    range.endGroupID = {1, 1, 1};
    pressure_graph(&range, nullptr, &g);
    return info[10];
  }
};

// Level 0 holds rows [0, size0); level 1 starts at row size0.
void levels(Graph &g, uint32_t size0, uint32_t size1) {
  g.info[levelBase(0)] = 0;
  g.info[levelSize(0)] = size0;
  g.info[levelBase(1)] = size0;
  g.info[levelSize(1)] = size1;
}

// Run the same walk on valid and corrupt input. Only the corrupt one
// may fault, with exactly its own bit.
template <class Setup>
int walk(const char *name, uint32_t op, uint32_t mode, uint32_t bit, Setup setup) {
  uint32_t bits[2];
  for (bool corrupt : {false, true}) {
    Graph g;
    setup(g, corrupt);
    bits[corrupt] = g.run(op, mode);
  }
  if (bits[0] || bits[1] != bit) {
    std::printf("%s: valid %u corrupt %u, expected fault %u\n", name, bits[0], bits[1], bit);
    return 1;
  }
  return 0;
}
}  // namespace

int main() {
  int failed = 0;
  // Union-find: a label above its own index would climb forever.
  failed |= walk("root", 16, 0, 1, [](Graph &g, bool corrupt) {
    g.info[4] = 1;
    g.info[6] = 1;
    g.rows[0].diagonal_0 = 1;
    if (corrupt) g.labels[1] = 3;
  });
  // Parent slot: a stale head points outside the next level.
  failed |= walk("attach", 10, 1, 2, [](Graph &g, bool corrupt) {
    levels(g, 1, 1);
    g.info[6] = 1;
    g.info[8] = 1;
    g.rows[0].diagonal_0 = 1;
    g.heads[0] = corrupt ? 3 : 1;
  });
  // Child sort: a child linked to itself would be inserted forever.
  failed |= walk("sortChildren", 11, 1, 4, [](Graph &g, bool corrupt) {
    levels(g, 1, 1);
    g.info[6] = 1;
    g.info[8] = 1;
    g.heads[1] = 0;
    g.links[0] = corrupt ? 0 : none;
  });
  // Aggregate: a retained child list longer than its count.
  failed |= walk("aggregate", 13, 1, 8, [](Graph &g, bool corrupt) {
    levels(g, 1, 1);
    g.info[4] = 2;
    g.rows[1].first_0 = 0;
    g.rows[1].count_1 = 1;
    g.links[0] = corrupt ? 0 : none;
  });
  // A single incoming edge is kept as is. Two edges to
  // the same parent still sum in place, in first-encounter order.
  for (bool duplicate : {false, true}) {
    Graph g;
    levels(g, 2, 2);
    g.info[0] = 2;
    g.info[3] = 2;
    g.info[4] = 2;
    g.info[6] = 1;
    g.info[8] = 1;
    g.heads[2] = 0;
    g.heads[3] = 1;
    g.rows[0] = {0, 2, 6.f, 2, none, 0};
    g.rows[1].parent_0 = 3;
    g.edges[0] = {1, 2.f};
    g.edges[1] = {duplicate ? 1u : none, 4.f};
    if (g.run(11, 1) || g.run(13, 1) ||
        g.rows[2].end_0 != (duplicate ? 3u : 4u) || g.edges[2].to_0 != 3 ||
        g.edges[2].weight_0 != (duplicate ? 3.f : 1.f) || g.rows[2].diagonal_0 != 3.f)
      ++failed;
  }
  // Room flood: a fine-level count smaller than the connected room.
  failed |= walk("growRoom", 17, 0, 16, [](Graph &g, bool corrupt) {
    levels(g, corrupt ? 1 : 2, 0);
    g.info[6] = 1;
    g.heads[0] = 0;
    g.rows[0] = {0, 1, 1.f, none, none, 0};
    g.rows[1] = {1, 2, 1.f, none, none, 0};
    g.edges[0] = {1, 1.f};
    g.edges[1] = {0, 1.f};
  });
  return failed;
}
