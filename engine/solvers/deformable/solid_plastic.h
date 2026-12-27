// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solve.h"
#include "plastic.h"

namespace physika::deformable {
// Return deviatoric logarithmic stretches in the elastic principal frame.
// The correction has determinant one, so the bulk projection and mass
// continue to use the bind volume. Columns follow the device Tet layout.
using Gradient = std::array<std::array<double,3>,3>;
inline bool flowMetric(std::array<Vec3,3> &inverse, double volume, const Gradient &gradient,
                       double &history, double plastic) {
  Gradient f{}, v{};
  for (U i = 0; i < 3; ++i) {
    v[i][i] = 1;
    for (U j = 0; j < 3; ++j)
      for (U k = 0; k < 3; ++k)
        f[i][j] += gradient[k][j] * inverse[i][k];
  }
  auto dot = [&](U i, U j) {
    double sum = 0;
    for (U k = 0; k < 3; ++k) sum += f[i][k]*f[j][k];
    return sum;
  };
  // Certify an elastic step before computing principal directions. For
  // C = F^T F with eigenvalues a,b,c, 18 * equivalent^2 is the sum of
  // log(a/b)^2 over unordered pairs. Each term is bounded by
  // (a-b)^2/(ab) since |x| <= |sinh(x)|. Their bounds sum to
  // tr(C) tr(adj C) / det(C) - 9. Stay well clear of cancellation in
  // near-singular determinants and of roundoff at the yield surface.
  const double a = dot(0,0), b = dot(1,1), c = dot(2,2);
  const double x = dot(0,1), y = dot(0,2), z = dot(1,2);
  const double trace = a+b+c;
  const double adj = a*b + b*c + c*a - x*x - y*y - z*z;
  const double determinant = a*(b*c-z*z) + x*(2*y*z-c*x) - b*y*y;
  const double limit = softBodyYield + (1/plastic-1)*history;
  if (determinant > .01*trace*trace*trace &&
      trace*adj < (9 + 18*limit*limit - 1e-10)*determinant) return false;

  // One-sided Jacobi SVD. Rotate F's columns and accumulate the same
  // rotations in V. No ordering or orientation choice for repeated roots.
  for (U sweep = 0; sweep < 12; ++sweep) {
    bool done = true;
    for (U i = 0; i < 2; ++i) for (U j = i+1; j < 3; ++j) {
      double a = dot(i,i), b = dot(j,j), c = dot(i,j);
      if (std::abs(c) <= 1e-13*std::sqrt(a*b)) continue;
      done = false;
      double tau = (b-a)/(2*c);
      double t = std::copysign(1.,tau)/(std::abs(tau)+std::hypot(1.,tau));
      double cs = 1/std::sqrt(1+t*t), sn = t*cs;
      for (auto *m : {&f, &v}) for (U k = 0; k < 3; ++k) {
        double x = (*m)[i][k], y = (*m)[j][k];
        (*m)[i][k] = cs*x-sn*y;
        (*m)[j][k] = sn*x+cs*y;
      }
    }
    if (done) break;
  }
  double e[3], mean = 0, norm = 0;
  for (U i = 0; i < 3; ++i) {
    e[i] = .5*std::log(dot(i,i));
    mean += e[i]/3;
  }
  for (double &x : e) {
    x -= mean;
    norm += x*x;
  }
  double equivalent = std::sqrt(2*norm/3);
  if (!std::isfinite(equivalent))
    throw core::Error("solid.plastic", "Singular deformation.", "Reduce the imposed displacement.");
  PlasticState state{0,history};
  state.advance(equivalent, softBodyYield, 1/plastic-1);
  if (!state.set) return false;
  history = state.accumulated;
  // Dm^-1 <- Dm^-1 V diag(exp(-delta)) V^T.
  Gradient correction{};
  for (U k = 0; k < 3; ++k) {
    double scale = std::exp(-state.set*e[k]/equivalent);
    for (U i = 0; i < 3; ++i) for (U j = 0; j < 3; ++j)
      correction[i][j] += v[k][i]*v[k][j]*scale;
  }
  auto old = inverse;
  for (U i = 0; i < 3; ++i) for (U j = 0; j < 3; ++j) {
    double x = 0;
    for (U k = 0; k < 3; ++k) x += old[k][j]*correction[k][i];
    if (!std::isfinite(float(x)))
      throw core::Error("solid.plastic", "Plastic rest overflow.", "Reduce the imposed displacement.");
    inverse[i][j] = float(x);
  }
  // Check the actual binary32 device metric after rounding. Large
  // anisotropy can destroy rank even when every entry stays finite.
  double det = 0;
  for (U i = 0; i < 3; ++i) {
    U j = (i+1)%3, k = (i+2)%3;
    auto &m = inverse;
    det += m[0][i]*(double(m[1][j])*m[2][k] - double(m[1][k])*m[2][j]);
  }
  if (!(std::abs(6*volume*det - 1) < .005))
    throw core::Error("solid.plastic", "Plastic rest metric lost volume precision.",
                      "Reduce distortion or improve tetrahedron quality.");
  return true;
}
inline bool flow(Tet &tet, const float *data, double &history, double plastic) {
  Gradient edges{};
  for (U k = 0; k < 3; ++k)
    for (U j = 0; j < 3; ++j)
      edges[k][j] = data[3*tet.vertices[k+1]+j] - data[3*tet.vertices[0]+j];
  return flowMetric(tet.inverse, tet.volume, edges, history, plastic);
}
} // namespace physika::deformable
