// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace physika::deformable {
struct Strands {
  using V = std::array<float, 3>;
  struct Segment {
    float length, inertia, inverseEA;
    float spin = 0, omega = 0;
  };
  struct Joint {
    V direction; // Outgoing rest tangent in the incoming Bishop frame.
    float bend, twist, restTwist = 0;
  };
  std::vector<uint32_t> offsets, points;
  std::vector<float> radii;
  std::vector<V> directors;
  V restGravity{}; // Gravitational load already carried by the authored shape.
  std::vector<V> preload; // Rest load resolved in the clamp frame.
  uint32_t targets = 0;
  std::vector<Segment> segments;
  std::vector<Joint> joints;
};
} // namespace physika::deformable
