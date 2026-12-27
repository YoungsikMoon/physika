// SPDX-License-Identifier: MIT OR Apache-2.0
// Chen, Vouga & Kaufman, Better Bending, sections 8 and 9.
// Regular half-cylinder and creased vee from evouga/better-bending
// 595120b8, with unit flexural rigidity. Integrate work of the generated
// production kernel, independently of any energy formula in the solver.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <cstring>
#include "cloth_solve.cpp"

namespace {
constexpr double pi = 3.141592653589793;

// Independent discrete beam reference for an isometric crease. Across
// one cell the integrated curvature vector is the jump of the tangents.
// Subtract its rest value, then load a unit Euler-Bernoulli spring in
// that direction. The legacy hinge capped deflection at 0.2 lever arms
// (moment 0.2 in units of rigidity / pitch). Integrate M d(curvature)
// numerically, without using the shader's angular potential or gradient.
// This checks the specified cap, not its calibration for a given fabric.
double beamWork(double rest, double angle) {
  double dx = (std::cos(angle) - 1) - (std::cos(rest) - 1);
  double dy = std::sin(angle) - std::sin(rest);
  constexpr int samples = 4096;
  double step = std::hypot(dx, dy) / samples, work = 0;
  for (int i = 0; i < samples; ++i)
    work += step * std::min((i + .5) * step, .2);
  return work;
}

// Read the generated local projection's force in the small-dt limit.
// Use the correction buffer so rounding the position cannot hide work.
struct Hinge {
  Edge_0 edge{};
  float x[12]{}, delta[12]{}, weights[4]{1,1,1,1};
  uint32_t words[145]{};
  Params_0 p{};
  Hinge() {
    edge.b_0 = 1;
    edge.c_0 = 2;
    edge.d_0 = 3;
    edge.fraction_0 = edge.projection_0 = .5f;
    edge.limit_0 = .1f;
    edge.compliance_0 = .25f;
    p.dt_0 = 1e-7f;
  }
  void project() {
    GlobalParams_0 g{};
    float position[12];
    std::copy_n(x, 12, position);
    std::fill_n(delta, 12, 0);
    g.pos_0 = {position, 12};
    g.weight_0 = {weights, 4};
    g.correction_0 = {delta, 12};
    g.edges_0 = {&edge, 1};
    g.elements_0 = {words, 145};
    KernelContext_0 context{&g};
    projectEdges_0(&p, 0, 1, &context);
    for (auto &v : delta) v /= p.dt_0 * p.dt_0;
  }
};

// One periodic row. Only the hinges parallel to the cylinder axis turn.
double work(double dx, double dy, double initial, double angle, bool quad,
            double scale = 1) {
  double energy = 0;
  int count = quad ? 2 : 1;
  for (int arm = 0; arm < count; ++arm) {
    Hinge h;
    int q = quad ? arm : 1;
    h.edge.projection_0 = .5f * (arm + q);
    h.edge.rest_0 = dx * std::abs(std::sin(initial / 2));
    h.edge.limit_0 = dx / 10;
    h.edge.compliance_0 = count * dx * dx * dx / (4 * dy);
    h.x[0] = -dx * scale;
    h.x[1] = arm * dy;
    h.x[4] = q * dy;
    h.x[10] = dy;
    constexpr int steps = 256;
    double step = (angle - initial) / steps;
    for (int i = 0; i < steps; ++i) {
      double t = initial + (i + .5) * step;
      h.x[3] = dx * scale * std::cos(t);
      h.x[5] = dx * scale * std::sin(t);
      h.project();
      energy += step * (h.delta[3] * h.x[5] - h.delta[5] * h.x[3]);
    }
  }
  return energy;
}

bool boundedFold() {
  Hinge h;
  auto &words = h.words;
  auto &x = h.x;
  x[4] = x[10] = 1;
  // A right-angle rest shape with both altitudes doubled must be
  // force-free at the driven target, even though the bind mesh is flat.
  words[2] = 25;
  words[26] = 37;
  words[29] = 33;
  x[0] = -2;
  x[5] = 2;
  for (int i = 0; i < 4; ++i) {
    words[33+i] = i+1;
    std::memcpy(words+37+27*i+10, x+3*i, 3*sizeof(float));
  }
  h.project();
  for (float v : h.delta) if (!(std::abs(v) < 1e-6)) return false;
  // A driven fold from rest changes no membrane length. The target
  // must select the direction even at exactly zero current gap.
  x[3] = 2;
  x[5] = 0;
  for (float sign : {-1.f, 1.f}) {
    float z = 2 * sign;
    std::memcpy(words+37+27+12, &z, sizeof(float));
    h.project();
    // The moment cap gives a force of 0.2 along the 45 degree bisector.
    if (std::abs(sign * h.delta[5] - .2f / std::sqrt(2.f)) > 1e-6f) return false;
  }
  // Two near-closed folds on opposite sides of pi differ only
  // infinitesimally. The driven gap must not pry them apart.
  x[3] = -2;
  x[5] = -.0001f;
  std::memcpy(words+37+27+10, x+3, 3*sizeof(float));
  x[5] = .0001f;
  h.project();
  if (!(h.delta[5] < 0 && h.delta[5] > -.001f)) return false;
  // Mirrored 120 degree folds have equal unsigned gaps but need a
  // nonzero correction towards closure along the shortest arc.
  x[3] = -1;
  x[5] = -std::sqrt(3.f);
  std::memcpy(words+37+27+10, x+3, 3*sizeof(float));
  x[5] = -x[5];
  h.project();
  if (!(h.delta[5] < 0 && h.delta[2] > 0)) return false;
  for (int k = 0; k < 3; ++k)
    if (std::abs(h.delta[k]+h.delta[k+3]+h.delta[k+6]+h.delta[k+9]) > 1e-6) return false;
  // Unequal current radii must still balance moments about +Y.
  x[0] = -4;
  h.project();
  float torque = x[5]*h.delta[3]-x[3]*h.delta[5]-x[0]*h.delta[2];
  if (!(std::abs(torque) < 1e-6f && h.delta[2] > 0)) return false;
  // A nearly collapsed, pinned edge cannot provide a reliable axis.
  x[1] = x[4] = 100;
  x[10] = 2e-18f;
  h.weights[2] = h.weights[3] = 0;
  h.project();
  for (float v : h.delta) if (v != 0) return false;
  h.weights[2] = h.weights[3] = 1;
  x[0] = -2;
  x[1] = 0;
  x[4] = x[10] = 1;
  x[3] = 0;
  x[5] = 2;
  std::memcpy(words+37+27+10, x+3, 3*sizeof(float));
  // Opposite targets interpolate through the edge while the actual
  // mesh remains healthy. No stale forces may survive that sample.
  for (int i = 0; i < 4; ++i) {
    std::memcpy(words+37+27*i+17, x+3*i, 3*sizeof(float));
  }
  float opposite = -x[0];
  std::memcpy(words+37+17, &opposite, sizeof(float));
  h.p.frac_0 = .5f;
  h.project();
  for (float v : h.delta) if (v != 0) return false;
  words[2] = 0;
  x[0] = -1;
  for (float height : {1.f, .1f, 1e-6f, 0.f})
    for (float width : {1.f, .1f, 1e-6f, 0.f}) {
      x[5] = height;
      x[10] = width;
      h.project();
      for (float v : h.delta) if (!(std::abs(v) < 8)) return false;
    }
  // The signed plastic target must open opposite sides of a flat hinge.
  x[3] = x[10] = 1;
  x[5] = 0;
  for (float sign : {-1.f, 1.f}) {
    h.edge.compressionDamping_0 = sign * .1f;
    h.project();
    if (!(h.delta[5] * sign > .19f)) return false;
  }
  return true;
}
} // namespace

int main() {
  if (!boundedFold())
    return 4;
  constexpr double radius = .0325, height = .122;
  for (bool quad : {false, true}) {
    for (int aspect : {1, 4}) {
      double last = 1;
      for (int n : {16, 32, 64, 128}) {
        double dx = pi * radius / n;
        int m = int(height * aspect / dx);
        double energy = work(dx, height / m, 0, pi / n, quad) * (n - 1) * m;
        double error = std::abs(energy / (pi * height / (2 * radius)) - 1);
        std::printf("quad %d aspect %d cells %d error %.7g\n", quad, aspect, n,
                    error);
        if (!(error < .55 * last && error < 1.1 / n))
          return 1;
        last = error;
      }
    }
    for (int n : {4, 8, 16, 32}) {
      double dx = .01 / n, dy = .1 / (10 * n), prior = 0;
      for (double fraction :
           {.75, .5, .375, .25, .1875, .125, .09375, .0625, .03125}) {
        double turn = pi * (1 - fraction);
        double energy = work(dx, dy, 0, turn, quad) * 10 * n;
        // The continuum crease has infinite energy. Keep the 1/dx
        // divergence and monotonicity through the sharpest fold.
        double normalized = energy * dx / .1;
        if (!(normalized > prior &&
              std::abs(normalized - beamWork(0, turn)) < .0001))
          return 2;
        prior = normalized;
      }
    }
    // Even with compressed arms a sharper fold must cost more work.
    for (double scale : {.5, .8}) {
      double prior = 0;
      for (int i = 1; i <= 18; ++i) {
        double energy = work(.01, .01, 0, i * pi / 18, quad, scale);
        if (!(energy > prior))
          return 5;
        prior = energy;
      }
    }
    // The local elastic rest gap is unsigned. Flattening a folded
    // panel costs work, then the mirrored configuration releases it.
    if (!(work(.01, .01, pi / 4, 0, quad) > 0 &&
          std::abs(work(.01, .01, pi / 4, -pi / 4, quad)) < .0001))
      return 3;
  }
}
