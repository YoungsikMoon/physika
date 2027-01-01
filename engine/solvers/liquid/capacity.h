// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/sparse.h"
#include "world/colliders.h"
#include <array>
#include <functional>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace physika::liquid {
// The study stream has no declared tank. Scene bakes replace these
// initial limits with their source and support bounds before admission.
inline constexpr uint32_t markerBlock=16384;
inline constexpr uint32_t markerLimit=1u<<21;
inline constexpr uint64_t patchBytes=128ull<<20;
// Sparse pressure hierarchy, vector pages and host-visible staging.
// An aligned tile contributes at most 512 + 64 + 8 + 1 + 1 + 1
// nodes, including at most 75 parent lists. Stop coarsening at the
// storage binding limit. Only the fine graph must always fit.
inline constexpr uint64_t pressureBase=264; // includes outlet readback and expansion upload
inline constexpr uint64_t pressureHost=268; // includes a double for fill error and float for outlet area
inline constexpr uint64_t pressureDevice=240;
// Whitewater changes the marker count at almost every substep.
// Keep the allocation size stable across small changes, without
// copying padding or changing the marker limit charged to the world.
inline size_t markerCapacity(size_t count) {
  constexpr size_t block=markerBlock;
  return (count+block-1)/block*block;
}

struct Capacity {
  uint32_t markers=markerLimit, tiles=4096;
  uint64_t patches=patchBytes;
  uint32_t wallPairs=UINT32_MAX; // Scene admission supplies the reserved pair count.
  uint64_t wallBudget=0;

  // After the per-tile face directory, keep the same payload space
  // for frozen patches as in the original 4096-tile study stream.
  static constexpr uint64_t patchCapacity(uint64_t count) {
    return patchBytes-4096ull*8*core::face_slots+count*8*core::face_slots;
  }

  // At most eight occupied centres per bulk marker, including the
  // nearest owner. Each centre contributes at most one node per level.
  // For a very sparse fill this is tighter than budgeting a full tank.
  static constexpr uint64_t pressureCells(uint64_t cells,uint32_t markers) {
    return std::min<uint64_t>(cells,48ull*markers);
  }
  static constexpr uint64_t maskBytes(uint64_t cells) { return sizeof(float)*cells; }
  static constexpr uint64_t hostBytes(uint64_t cells,uint32_t markers,bool flux=false) {
    return (flux ? maskBytes(cells):0)+pressureBase*cells+pressureHost*pressureCells(cells,markers);
  }

  // One timing row per mobile receiver. Only a lone free body
  // can drift more than once before the next liquid boundary.
  static constexpr uint64_t timingBytes(uint32_t bodies,uint32_t steps) {
    return 16+sizeof(world::TimedImpulse)*std::max(bodies,steps);
  }

  // One binding per contact column. The trapped list has a count word.
  // Two contact shares per marker follow a directory of body loads.
  static uint32_t markerRange(uint64_t binding,uint32_t bodies,uint32_t steps=1) {
    uint64_t limit=std::min<uint64_t>(binding,UINT32_MAX);
    uint64_t header=128ull*bodies+timingBytes(bodies,steps);
    if(limit<=header) return 0;
    return uint32_t(std::min((limit-4)/48,(limit-header)/40)/markerBlock)*markerBlock;
  }
  static uint32_t tileRange(uint64_t binding,uint64_t links=0) {
    // Three moving face moments, the patch directory, and one
    // fine graph node per cell and possible distance limit.
    uint64_t limit=std::min<uint64_t>(binding,UINT32_MAX);
    if(limit<patchCapacity(0)) return 0;
    auto directory=(limit-patchCapacity(0))/(8*core::face_slots);
    if(links>limit/56) return 0;
    auto fine=(limit/56-links)/512;
    return uint32_t(std::min({limit/(60*512),directory,fine}));
  }
  // Same grid costs at admission and during growth. The contact
  // columns need space for the larger of the marker and cell counts.
  static uint64_t gridBytes(uint32_t tiles,uint32_t markers,uint32_t bound,bool viscous) {
    uint64_t cells=512ull*tiles;
    return 468*cells+pressureDevice*pressureCells(cells,bound)+patchCapacity(tiles)+
           (cells>markers ? 48*(markerCapacity(cells)-markers):0)+
           (viscous ? 6ull*tiles*core::face_slots*sizeof(float):0);
  }

  // Tiles and markers draw on the same scratch. Find each upper limit
  // with the other at its admitted size. Charge more tiles only when
  // transfer actually uses them, before allocating any of their pages.
  std::function<uint32_t(uint32_t)> grant;
  uint32_t covered=0;
  template<class Fits>
  void extend(uint32_t maxTiles,uint32_t maxMarkers,Fits fits) {
    covered=tiles;
    while(tiles<maxTiles) {
      auto mid=tiles+(maxTiles-tiles+1)/2;
      if(fits(mid,markers)) tiles=mid;
      else maxTiles=mid-1;
    }
    grant=[base=markers,maxMarkers,fits](uint32_t active) {
      uint32_t lo=base/markerBlock,hi=maxMarkers/markerBlock;
      while(lo<hi) {
        auto mid=(lo+hi+1)/2;
        if(fits(active,mid*markerBlock)) lo=mid;
        else hi=mid-1;
      }
      return lo*markerBlock;
    };
    markers=grant(covered);
  }
  // Compaction can discard every candidate in a burst without
  // releasing its reservation. Return that memory before the next
  // grid uses it, including across a change in the world's budget.
  template<class T>
  void trim(std::vector<T> &rows) const {
    if(rows.capacity()>markers && rows.size()<=markers)
      std::vector<T>(rows).swap(rows);
  }
  void cover(uint32_t count) {
    if(!grant || count<=covered) return;
    covered=count;
    patches=patchCapacity(count);
    markers=grant(count);
  }
};

// Independent groups span rows once the X count exceeds Vulkan's
// guaranteed range. The shader uses the same 1024-group row pitch.
constexpr std::array<uint32_t,3> liquidGroups(uint32_t n) {
  uint32_t x=n/128+(n%128!=0);
  if(x<=65535) return {x,1,1};
  return {1024,(x+1023)/1024,1};
}

// Preserve existing IDs and therefore spray samples on smaller bakes.
// A second namespace holds larger birth ordinals without wrapping into
// the following tick. The clock bound is checked at admission.
struct ParticleIds {
  const uint64_t *old;
  size_t count;
  uint64_t at(uint64_t tick,uint32_t row) const {
    if(row<count) return old[row];
    if(row<(1u<<23)-1) return (tick<<23)+row+1;
    return (1ull<<63)|(tick<<32)|row;
  }
};
} // namespace physika::liquid
