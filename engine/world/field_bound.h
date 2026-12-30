// SPDX-License-Identifier: MIT OR Apache-2.0
// Law 4, for the time step of gas and liquid: what kernels/laws/fields.slang makes at most.
#pragma once
#include <algorithm>
#include <cmath> // for fluid.h, which can't include it
#include "solvers/rigid/setup.h"
#include "kernels/laws/fluid.h"

namespace physika::world {
// No receiver within `reach` metres of the field's object and of each of its sources gets a longer Push::force from one of them, whatever
// its velocity. INFINITY: there is no bound.
inline float field_bound(const Field &f, float reach) {
  // A falloff weakens. The host's samples have no bound.
  if (f.distance.power < 0 || f.radial.power < 0 || f.type == "TEXTURE" || f.type == "FLUID_FLOW") return INFINITY;
  const float s = f.weight * (std::abs(f.strength) + (noiseMean + noiseWidth) * std::abs(f.noise));
  float most = s;
  if (f.type == "FORCE" && f.inverse_square && s > 0) most = f.distance.minimum > 0 ? s / (f.distance.minimum * f.distance.minimum) : INFINITY;
  if (f.type == "VORTEX") most = f.shape == "POINT" ? s * reach : s * reach * std::sqrt(1 + s * s);
  if (f.type == "HARMONIC") most = s * std::max(std::abs(f.size), reach - f.size);
  if (f.type == "TURBULENCE") most = s * (3.465f * stirringRms); // two unit waves per axis, 2 sqrt(3) rounded up
  if (f.type == "MAGNET" || f.type == "DRAG" || f.type == "CHARGE" || f.type == "LENNARDJ") most = 0;
  if (f.type == "GUIDE") most = reach;
  return most / f.fps;
}
} // namespace physika::world
