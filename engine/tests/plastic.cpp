// SPDX-License-Identifier: MIT OR Apache-2.0
#include "../solvers/deformable/plastic.h"
#include <stdexcept>

using physika::deformable::PlasticState;

void near(double x, double expected) {
  if (!(std::abs(x - expected) < 1e-11)) throw std::runtime_error("bilinear bar mismatch");
}

int main() {
  // Unit area, unit length, E=1000 Pa, yield=50 Pa, H=250 Pa.
  // Tangent 200 Pa. At 25% extension stress is 90 Pa.
  PlasticState bar;
  near(bar.fold(3.14159265f), 3.14159265f);
  near(bar.fold(.5), .5);
  near(bar.fold(-1.6f), -1.6f);
  near(bar.fold(-3.13f), -3.13f);
  near(bar.fold(3.13f), -3.14159265f);
  near(bar.fold(.5f), -3.14159265f);
  near(bar.fold(-2.9f), -2.9f);
  double work = 0, heat = 0, stress = 0;
  for (int i = 1; i <= 250; ++i) {
    double strain = i * .001;
    heat += 1000 * bar.advance(strain, .05, .25);
    double next = 1000 * (strain - bar.set);
    work += .0005 * (stress + next);
    stress = next;
    near(stress, i <= 50 ? i : 50 + (i - 50)*.2);
  }
  near(heat, 8);
  near(work, heat + 125*bar.accumulated*bar.accumulated + stress*stress/2000);
  for (int i = 0; i < 1000; ++i) near(bar.advance(.25, .05, .25), 0);
  near(bar.advance(.16, .05, .25), 0);
  near(bar.set, .16);
  near(bar.advance(.02, .05, .25), .002);
  near(bar.set, .12);
  near(bar.accumulated, .20);
}
