// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <chrono>
#include <cstdint>
#include <cstddef>

namespace physika::gpu::timing {
using Clock = std::chrono::steady_clock;

// Submission through observed completion encloses even a buffer whose
// own GPU clock is unavailable. Queueing only makes this more conservative.
inline uint64_t wall_ns(Clock::time_point submitted) {
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - submitted).count();
  return ns > 0 ? uint64_t(ns) : 1;
}

// Charge the enclosing interval in full for an unusable sample. Check
// before converting, including NaN, infinity and sub-nanosecond results.
inline uint64_t bounded(double ns, uint64_t enclosing) {
  return ns >= 1 && ns < double(enclosing) ? uint64_t(ns) : enclosing;
}

inline uint64_t buffer_ns(double start, double end, uint64_t wall) {
  return start > 0 ? bounded((end - start) * 1e9, wall) : wall;
}

inline bool valid(uint64_t a, uint64_t b) {
  return a && a < b && b != UINT64_MAX;
}

inline double calibration(uint64_t cpu, uint64_t gpu, uint64_t c, uint64_t g) {
  return valid(cpu, c) && valid(gpu, g) ? double(c - cpu) / (g - gpu) : 0;
}

template <class Sample>
inline void metal_samples(const Sample* t, size_t bytes, double period, uint64_t buffer,
                          uint64_t* times, size_t count) {
  if (bytes != count * 2 * sizeof(*t)) t = nullptr;
  for (size_t i = 0; i < count; ++i) {
    auto a = t ? t[2 * i].timestamp : 0;
    auto b = t ? t[2 * i + 1].timestamp : 0;
    times[i] = valid(a, b) ? bounded((b - a) * period, buffer) : buffer;
  }
}

// Vulkan timestamps may wrap at the queue's timestampValidBits.
inline uint64_t vulkan_ns(uint64_t a, uint64_t b, uint64_t mask, double period, uint64_t enclosing) {
  return (a & mask) && (b & mask) ? bounded(((b - a) & mask) * period, enclosing) : enclosing;
}

// Vulkan has no independent GPU interval. Only trust the outer queries
// as a bound if both edge pairs are intact and all samples fit inside.
// Compact pairs in place after checking the complete range.
inline void vulkan_samples(uint64_t* stamps, size_t count, uint64_t mask, double period, uint64_t wall) {
  auto first = stamps[0], last = stamps[2 * count - 1];
  auto span = (last - first) & mask;
  auto buffer = vulkan_ns(first, last, mask, period, wall);
  for (size_t i = 0; i < count; ++i) {
    auto a = stamps[2 * i], b = stamps[2 * i + 1];
    if (((a - first) & mask) > span || ((b - first) & mask) > span ||
        ((i == 0 || i + 1 == count) && vulkan_ns(a, b, mask, period, wall) == wall)) {
      buffer = wall;
      break;
    }
  }
  for (size_t i = 0; i < count; ++i)
    stamps[i] = vulkan_ns(stamps[2 * i], stamps[2 * i + 1], mask, period, buffer);
}
}  // namespace physika::gpu::timing
