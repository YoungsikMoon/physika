// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>

namespace physika::deformable {
// Dimensionless first yield in axial engineering or equivalent log strain.
inline constexpr double softBodyYield = .05;

// Scalar rate-independent return mapping. Input and history are measured
// from the bind metric. h is hardening modulus / elastic modulus.
struct PlasticState {
  double set = 0, accumulated = 0;
  double angle = 0;

  // Select the nearest continuation across the +/- pi cut. The
  // collision surface bounds physical folds to a single half turn.
  float fold(float principal) {
    constexpr float pi = 3.14159265f;
    float delta = principal - float(angle);
    angle = delta > pi ? -pi : delta < -pi ? pi : principal;
    return float(angle);
  }

  // Return irreversible work per unit reference volume divided by E.
  double advance(double strain, double yield, double h) {
    double trial = strain - set;
    double excess = std::abs(trial) - (yield + h * accumulated);
    if (excess <= 0) return 0;
    double increment = excess / (1 + h);
    set += std::copysign(increment, trial);
    accumulated += increment;
    return yield * increment;
  }
};
} // namespace physika::deformable
